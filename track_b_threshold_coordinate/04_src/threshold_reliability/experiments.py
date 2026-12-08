from __future__ import annotations

import hashlib
import math
from typing import Callable

import torch
from scipy.stats import beta

from .model import (
    IssueContext, bridge, candidate_bounds, choose_action, failure_probability,
    frechet_outer, inverse_bridge,
)
from .registry import Registry


Emit = Callable[[dict[str, object]], None]


def _costs(registry: Registry) -> dict[str, float]:
    return {
        action: float(registry.get(f"decision.cost_{action.lower()}"))
        for action in ("CONTINUE", "DERATE", "STOP", "REFUSE")
    }


def _role_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def _device(registry: Registry) -> torch.device:
    requested = registry.get("compute.device")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("registered CUDA device is unavailable")
    return torch.device(requested)


def _common_row(experiment: str, scenario: str, seed: int) -> dict[str, object]:
    return {
        "experiment": experiment, "scenario": scenario, "domain": "CONTROLLED",
        "seed": seed, "horizon": None, "model": "FINITE_REFERENCE",
        "sharp": True, "fallback": None, "status": "NOT_TESTED",
        "outcome_revealed_after_commit": True,
        "authorization": "EXPLORATORY_SYNTHETIC_ONLY",
    }


def _simulate_e1_group(
    *, n_units: int, seed: int, device: torch.device, dtype: torch.dtype,
    horizon: int, initial: float, slow: float, fast: float,
    shock_probability: float, shock_size: float, action: str,
    derate_multiplier: float,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(seed)
    permutation = torch.randperm(n_units, generator=generator, device=device)
    branch_fast = (permutation % 2).to(dtype=dtype)
    drift = slow + (fast - slow) * branch_fast
    shocks = (torch.rand((n_units, horizon), generator=generator, device=device,
                         dtype=dtype) < shock_probability).to(dtype)
    base_paths = initial + torch.cumsum(drift[:, None] + shock_size * shocks, dim=1)
    if action in {"STOP", "REFUSE"}:
        action_paths = torch.full_like(base_paths, initial)
    else:
        multiplier = derate_multiplier if action == "DERATE" else 1.0
        action_paths = initial + torch.cumsum(
            drift[:, None] * multiplier + shock_size * shocks, dim=1)
    return {
        "branch_fast": branch_fast, "shocks": shocks, "base_paths": base_paths,
        "action_paths": action_paths,
    }


def _clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta.ppf(1.0 - delta, k + 1, n - k))


def run_e1(registry: Registry, emit: Emit) -> tuple[list[dict], list[dict]]:
    device = _device(registry)
    dtype = torch.float64
    seed0 = int(registry.get("project.seed"))
    n_units = int(registry.get("simulation.n_units"))
    repetitions = int(registry.get("simulation.replicates"))
    fraction = float(registry.get("simulation.calibration_fraction"))
    calibration_n = int(round(n_units * fraction))
    horizon = int(registry.get("simulation.horizon"))
    initial = float(registry.get("simulation.initial_state"))
    threshold = float(registry.get("simulation.threshold"))
    slow = float(registry.get("simulation.slow_drift"))
    fast = float(registry.get("simulation.fast_drift"))
    p_shock = float(registry.get("simulation.shock_probability"))
    shock_size = float(registry.get("simulation.shock_size"))
    curvatures = tuple(float(q) for q in registry.get("simulation.bridge_curvatures"))
    alpha = float(registry.get("decision.alpha"))
    delta = float(registry.get("decision.delta"))
    derate = float(registry.get("simulation.derate_multiplier"))
    costs = _costs(registry)
    failure_cost = float(registry.get("decision.failure_cost"))
    summaries, traces = [], []

    committed_context = IssueContext(
        physical_unit="COHORT", role="EVALUATION",
        threshold_semantics="LATENT_EQUIVARIANT",
        candidate_drifts=(slow, fast), candidate_curvatures=curvatures,
        horizon=horizon,
    )
    calibration_candidate = choose_action(
        context=committed_context, initial_state=initial, threshold=threshold,
        shock_probability=p_shock, shock_size=shock_size, alpha=alpha,
        derate_multiplier=derate, costs=costs, failure_cost=failure_cost,
    )
    bounds_by_semantics = {
        semantics: candidate_bounds(
            drifts=(slow, fast), curvatures=curvatures, semantics=semantics,
            initial_state=initial, horizon=horizon, threshold=threshold,
            shock_probability=p_shock, shock_size=shock_size,
            action_multiplier=1.0,
        )[:2]
        for semantics in (
            "LATENT_EQUIVARIANT", "OBSERVED_OPERATIONAL", "PHYSICAL_PROXY")
    }

    for replicate in range(repetitions):
        seed = seed0 + 1000 + replicate * 2
        evaluation_n = n_units - calibration_n
        calibration = _simulate_e1_group(
            n_units=calibration_n, seed=seed, device=device, dtype=dtype,
            horizon=horizon, initial=initial, slow=slow, fast=fast,
            shock_probability=p_shock, shock_size=shock_size,
            action=str(calibration_candidate["action"]),
            derate_multiplier=derate,
        )
        calibration_action_failure = torch.any(
            calibration["action_paths"] >= threshold, dim=1)
        calibration_failures = int(calibration_action_failure.sum().item())
        calibration_upper = _clopper_pearson_upper(
            calibration_failures, calibration_n, delta)
        calibration_pass = calibration_upper <= alpha
        final_action = (
            str(calibration_candidate["action"]) if calibration_pass else "REFUSE")
        final_fallback = None if calibration_pass else "STOP"
        evaluation = _simulate_e1_group(
            n_units=evaluation_n, seed=seed + 1, device=device, dtype=dtype,
            horizon=horizon, initial=initial, slow=slow, fast=fast,
            shock_probability=p_shock, shock_size=shock_size,
            action=final_action, derate_multiplier=derate,
        )
        branch_fast = torch.cat((calibration["branch_fast"], evaluation["branch_fast"]))
        shocks = torch.cat((calibration["shocks"], evaluation["shocks"]))
        base_paths = torch.cat((calibration["base_paths"], evaluation["base_paths"]))
        action_paths = torch.cat((calibration["action_paths"], evaluation["action_paths"]))
        base_failure = torch.any(base_paths >= threshold, dim=1)
        action_failure = torch.any(action_paths >= threshold, dim=1)
        mismatch_equiv = torch.zeros(n_units, dtype=torch.int64, device=device)
        mismatch_observed = torch.zeros_like(mismatch_equiv)
        proxy_failures = []
        for curvature in curvatures:
            if curvature == 0.0:
                transformed = base_paths
                transformed_threshold = threshold
            else:
                transformed = (
                    -1.0 + torch.sqrt(1.0 + 4.0 * curvature * base_paths)
                ) / (2.0 * curvature)
                transformed_threshold = inverse_bridge(threshold, curvature)
            observed = transformed + curvature * transformed.square()
            equiv_failure = torch.any(transformed >= transformed_threshold, dim=1)
            observed_failure = torch.any(observed >= threshold, dim=1)
            proxy_failure = torch.any(transformed >= threshold, dim=1)
            mismatch_equiv += (equiv_failure != base_failure).to(torch.int64)
            mismatch_observed += (observed_failure != base_failure).to(torch.int64)
            proxy_failures.append(proxy_failure)

        cpu_branch = branch_fast.to(torch.int64).cpu().tolist()
        cpu_shocks = shocks.sum(dim=1).to(torch.int64).cpu().tolist()
        cpu_base = base_failure.to(torch.int64).cpu().tolist()
        cpu_action = action_failure.to(torch.int64).cpu().tolist()
        cpu_eq = mismatch_equiv.cpu().tolist()
        cpu_obs = mismatch_observed.cpu().tolist()
        cpu_proxy = torch.stack(proxy_failures, dim=1).to(torch.int64).cpu().tolist()
        calibration_ids, evaluation_ids = [], []
        for unit in range(n_units):
            physical_unit = f"E1:r{replicate}:u{unit}"
            role = "CALIBRATION" if unit < calibration_n else "EVALUATION"
            (calibration_ids if role == "CALIBRATION" else evaluation_ids).append(physical_unit)
            for semantics in (
                    "LATENT_EQUIVARIANT", "OBSERVED_OPERATIONAL", "PHYSICAL_PROXY"):
                row = _common_row("E1", "GAUGE_AND_FIBER", seed)
                row.update({
                    "physical_unit": physical_unit, "role": role,
                    "threshold_semantics": semantics, "horizon": horizon,
                    "model": "QUADRATIC_GAUGE_FAMILY",
                    "q_lower": bounds_by_semantics[semantics][0],
                    "q_upper": bounds_by_semantics[semantics][1],
                    "identification_route": "SET",
                    "action": (
                        calibration_candidate["action"] if role == "CALIBRATION"
                        else final_action
                    ),
                    "fallback": None if role == "CALIBRATION" else final_fallback,
                    "action_basis": "LATENT_EQUIVARIANT",
                    "true_branch": "FAST" if cpu_branch[unit] else "SLOW",
                    "shock_count": cpu_shocks[unit],
                    "failed": cpu_base[unit],
                    "action_failed": cpu_action[unit],
                    "calibration_upper": calibration_upper,
                    "calibration_pass": calibration_pass,
                    "pathwise_mismatch": (
                        cpu_eq[unit] if semantics == "LATENT_EQUIVARIANT"
                        else cpu_obs[unit] if semantics == "OBSERVED_OPERATIONAL"
                        else None
                    ),
                    "coordinate_failures": cpu_proxy[unit] if semantics == "PHYSICAL_PROXY" else None,
                })
                emit(row)
        traces.append({
            "experiment": "E1", "replicate": replicate, "seed": seed,
            "calibration_count": len(calibration_ids),
            "evaluation_count": len(evaluation_ids),
            "calibration_id_hash": _role_hash(calibration_ids),
            "evaluation_id_hash": _role_hash(evaluation_ids),
            "roles_disjoint": not set(calibration_ids).intersection(evaluation_ids),
            "truth_visible_before_commit": False,
            "calibration_candidate_action": calibration_candidate["action"],
            "calibration_failures": calibration_failures,
            "calibration_upper": calibration_upper,
            "evaluation_action": final_action,
        })
        summaries.append({
            "experiment": "E1", "replicate": replicate,
            "equivariant_mismatch_count": int(sum(cpu_eq)),
            "observed_mismatch_count": int(sum(cpu_obs)),
            "slow_failure_rate": sum(
                failure for failure, branch in zip(cpu_base, cpu_branch) if not branch
            ) / max(1, cpu_branch.count(0)),
            "fast_failure_rate": sum(
                failure for failure, branch in zip(cpu_base, cpu_branch) if branch
            ) / max(1, cpu_branch.count(1)),
            "structural_lower": bounds_by_semantics["LATENT_EQUIVARIANT"][0],
            "structural_upper": bounds_by_semantics["LATENT_EQUIVARIANT"][1],
            "calibration_upper": calibration_upper,
            "calibration_pass": calibration_pass,
            "committed_action": final_action, "device": str(device),
        })
    return summaries, traces


def run_e4(registry: Registry, emit: Emit) -> tuple[list[dict], list[dict]]:
    device = _device(registry)
    dtype = torch.float64
    seed0 = int(registry.get("project.seed"))
    n_units = int(registry.get("simulation.n_units"))
    repetitions = int(registry.get("simulation.replicates"))
    soft = float(registry.get("competing.soft_survival"))
    hard = float(registry.get("competing.hard_survival"))
    half = float(registry.get("competing.margin_half_width"))
    soft_interval = (max(0.0, soft - half), min(1.0, soft + half))
    hard_interval = (max(0.0, hard - half), min(1.0, hard + half))
    lower, upper = frechet_outer(soft_interval, hard_interval)
    summaries, traces = [], []
    modes = ("COMONOTONE", "INDEPENDENT", "COUNTERMONOTONE")
    for replicate in range(repetitions):
        for mode_index, mode in enumerate(modes):
            seed = seed0 + 2000 + replicate * len(modes) + mode_index
            generator = torch.Generator(device=device).manual_seed(seed)
            u = torch.rand(n_units, generator=generator, device=device, dtype=dtype)
            soft_survival = u < soft
            if mode == "COMONOTONE":
                hard_survival = u < hard
            elif mode == "COUNTERMONOTONE":
                hard_survival = u > (1.0 - hard)
            else:
                v = torch.rand(n_units, generator=generator, device=device, dtype=dtype)
                hard_survival = v < hard
            joint = soft_survival & hard_survival
            cpu_soft = soft_survival.to(torch.int64).cpu().tolist()
            cpu_hard = hard_survival.to(torch.int64).cpu().tolist()
            cpu_joint = joint.to(torch.int64).cpu().tolist()
            ids = []
            for unit, (s_value, h_value, j_value) in enumerate(
                    zip(cpu_soft, cpu_hard, cpu_joint)):
                physical_unit = f"E4:r{replicate}:{mode}:u{unit}"
                ids.append(physical_unit)
                row = _common_row("E4", mode, seed)
                row.update({
                    "physical_unit": physical_unit, "role": "POST_HOC_AUDIT",
                    "threshold_semantics": "COMPETING_SURVIVAL", "horizon": 1,
                    "model": "BERNOULLI_COUPLING", "q_lower": 1.0 - upper,
                    "q_upper": 1.0 - lower, "identification_route": "SET",
                    "action": "NOT_APPLICABLE", "soft_survival": s_value,
                    "hard_survival": h_value, "joint_survival": j_value,
                    "joint_outer_lower": lower, "joint_outer_upper": upper,
                })
                emit(row)
            empirical = sum(cpu_joint) / n_units
            summaries.append({
                "experiment": "E4", "replicate": replicate, "mode": mode,
                "soft_empirical": sum(cpu_soft) / n_units,
                "hard_empirical": sum(cpu_hard) / n_units,
                "joint_empirical": empirical, "outer_lower": lower,
                "outer_upper": upper, "contained": lower <= empirical <= upper,
                "device": str(device),
            })
            traces.append({
                "experiment": "E4", "replicate": replicate, "seed": seed,
                "mode": mode, "post_hoc_count": len(ids),
                "physical_unit_id_hash": _role_hash(ids),
                "truth_visible_before_commit": False,
            })
    return summaries, traces


def _allowed_curvatures(all_curvatures: tuple[float, ...], anchors: int) -> tuple[float, ...]:
    if anchors <= 0:
        return all_curvatures
    if anchors == 1:
        return all_curvatures[:2]
    return (all_curvatures[1],)


def _clopper_pearson_zero_upper(n: int, delta: float) -> float:
    return 1.0 - delta ** (1.0 / n)


def run_e5(registry: Registry, emit: Emit) -> tuple[list[dict], list[dict]]:
    seed = int(registry.get("project.seed")) + 3000
    initial = float(registry.get("simulation.initial_state"))
    threshold = float(registry.get("simulation.threshold"))
    horizon = int(registry.get("simulation.horizon"))
    slow = float(registry.get("simulation.slow_drift"))
    fast = float(registry.get("simulation.fast_drift"))
    extreme = float(registry.get("simulation.extreme_drift"))
    p_shock = float(registry.get("simulation.shock_probability"))
    shock_size = float(registry.get("simulation.shock_size"))
    curvatures = tuple(float(q) for q in registry.get("simulation.bridge_curvatures"))
    assets = tuple(int(n) for n in registry.get("simulation.asset_counts"))
    anchors = tuple(int(a) for a in registry.get("simulation.anchor_allowed_counts"))
    edges = tuple(int(e) for e in registry.get("simulation.protocol_edge_counts"))
    alpha = float(registry.get("decision.alpha"))
    delta = float(registry.get("decision.delta"))
    derate = float(registry.get("simulation.derate_multiplier"))
    costs = _costs(registry)
    failure_cost = float(registry.get("decision.failure_cost"))
    summaries = []
    scenarios = {
        "REVEALED_SLOW": (slow,),
        "UNRESOLVED_SLOW_FAST": (slow, fast),
        "REVEALED_EXTREME": (extreme,),
    }
    for n in assets:
        empirical_upper = _clopper_pearson_zero_upper(n, delta)
        for anchor_count in anchors:
            allowed_q = _allowed_curvatures(curvatures, anchor_count)
            for edge_count in edges:
                for scenario, base_drifts in scenarios.items():
                    drifts = base_drifts
                    if scenario == "UNRESOLVED_SLOW_FAST" and edge_count > 0:
                        drifts = (slow,)
                    context = IssueContext(
                        physical_unit="RESOURCE_PLAN", role="PLANNING",
                        threshold_semantics="PHYSICAL_PROXY",
                        candidate_drifts=drifts, candidate_curvatures=allowed_q,
                        horizon=horizon,
                    )
                    decision = choose_action(
                        context=context, initial_state=initial, threshold=threshold,
                        shock_probability=p_shock, shock_size=shock_size,
                        alpha=alpha, derate_multiplier=derate, costs=costs,
                        failure_cost=failure_cost,
                    )
                    _, structural_upper, _ = candidate_bounds(
                        drifts=drifts, curvatures=allowed_q,
                        semantics="PHYSICAL_PROXY", initial_state=initial,
                        horizon=horizon, threshold=threshold,
                        shock_probability=p_shock, shock_size=shock_size,
                        action_multiplier=1.0,
                    )
                    best_drifts = (slow,) if scenario == "UNRESOLVED_SLOW_FAST" else drifts
                    _, best_upper, _ = candidate_bounds(
                        drifts=best_drifts,
                        curvatures=_allowed_curvatures(curvatures, max(anchors)),
                        semantics="PHYSICAL_PROXY", initial_state=initial,
                        horizon=horizon, threshold=threshold,
                        shock_probability=p_shock, shock_size=shock_size,
                        action_multiplier=1.0,
                    )
                    if structural_upper > alpha and best_upper <= alpha:
                        diagnosis = "DESIGN_STOP"
                    elif structural_upper > alpha:
                        diagnosis = "OBSERVABILITY_STOP"
                    elif empirical_upper > alpha:
                        diagnosis = "ASSET_STOP"
                    else:
                        diagnosis = "CERTIFIABLE"
                    reported_action = decision["action"]
                    reported_fallback = decision["fallback"]
                    if empirical_upper > alpha and reported_action in {"CONTINUE", "DERATE"}:
                        reported_action = "REFUSE"
                        reported_fallback = "STOP"
                    row = _common_row("E5", scenario, seed)
                    row.update({
                        "physical_unit": "RESOURCE_PLAN", "role": "PLANNING",
                        "threshold_semantics": "PHYSICAL_PROXY", "horizon": horizon,
                        "model": "FINITE_RESOURCE_FRONTIER", "q_lower": None,
                        "q_upper": structural_upper, "sharp": False,
                        "identification_route": "SET", "action": reported_action,
                        "fallback": reported_fallback, "asset_count": n,
                        "anchor_count": anchor_count, "protocol_edge_count": edge_count,
                        "empirical_upper": empirical_upper,
                        "structural_upper": structural_upper, "diagnosis": diagnosis,
                        "candidate_curvatures": list(allowed_q),
                        "candidate_drifts": list(drifts),
                    })
                    emit(row)
                    summaries.append({
                        "experiment": "E5", "scenario": scenario,
                        "asset_count": n, "anchor_count": anchor_count,
                        "protocol_edge_count": edge_count,
                        "structural_upper": structural_upper,
                        "empirical_upper": empirical_upper,
                        "diagnosis": diagnosis, "action": reported_action,
                        "fallback": reported_fallback,
                    })
    invalid_context = IssueContext(
        physical_unit="RESOURCE_PLAN", role="PLANNING",
        threshold_semantics="NONE", candidate_drifts=(slow,),
        candidate_curvatures=curvatures, horizon=horizon,
    )
    invalid = choose_action(
        context=invalid_context, initial_state=initial, threshold=threshold,
        shock_probability=p_shock, shock_size=shock_size, alpha=alpha,
        derate_multiplier=derate, costs=costs, failure_cost=failure_cost,
    )
    invalid_row = _common_row("E5", "INVALID_SEMANTICS", seed)
    invalid_row.update({
        "physical_unit": "RESOURCE_PLAN", "role": "PLANNING",
        "threshold_semantics": "NONE", "horizon": horizon,
        "model": "FINITE_RESOURCE_FRONTIER", "q_lower": None, "q_upper": None,
        "sharp": False, "identification_route": "REFUSE",
        "action": invalid["action"], "fallback": invalid["fallback"],
        "asset_count": None, "anchor_count": None, "protocol_edge_count": None,
        "empirical_upper": None, "structural_upper": None,
        "diagnosis": "MODEL_STOP", "candidate_curvatures": list(curvatures),
        "candidate_drifts": [slow],
    })
    emit(invalid_row)
    summaries.append({
        "experiment": "E5", "scenario": "INVALID_SEMANTICS",
        "diagnosis": "MODEL_STOP", "action": invalid["action"],
        "fallback": invalid["fallback"],
    })
    return summaries, [{
        "experiment": "E5", "seed": seed, "role": "PLANNING",
        "frontier_row_count": len(summaries) - 1,
        "truth_visible_before_commit": False,
    }]


def run_synthetic(registry: Registry, emit: Emit) -> tuple[list[dict], list[dict]]:
    summaries, traces = [], []
    for function in (run_e1, run_e4, run_e5):
        experiment_summary, experiment_trace = function(registry, emit)
        summaries.extend(experiment_summary)
        traces.extend(experiment_trace)
    return summaries, traces
