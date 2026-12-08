from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm

from .real_data import CellTrajectory, load_snl
from .registry import Registry

Emit = Callable[[dict[str, object]], None]


def _base(experiment: str, scenario: str, cell: str, role: str, domain: str) -> dict[str, object]:
    return {
        "experiment": experiment, "scenario": scenario, "domain": domain,
        "physical_unit": cell, "role": role, "seed": None, "horizon": None,
        "model": "OBSERVED_EVENT", "sharp": True, "fallback": None,
        "status": "NOT_TESTED", "outcome_revealed_after_commit": role == "EVALUATION",
        "authorization": "EXPLORATORY_REAL_OBSERVED_EVENT_ONLY",
        "threshold_semantics": "OBSERVED_OPERATIONAL", "q_lower": None,
        "q_upper": None, "identification_route": "POINT", "action": "NOT_APPLICABLE",
    }


def _km(cells: list[CellTrajectory], confidence: float) -> list[dict[str, float | int]]:
    if not cells:
        return []
    times = sorted({cell.event_cycle if cell.event_cycle is not None else cell.censor_cycle for cell in cells})
    survival = 1.0
    greenwood = 0.0
    z = float(norm.ppf((1.0 + confidence) / 2.0))
    output = []
    for time in times:
        at_risk = sum(
            (cell.event_cycle is not None and cell.event_cycle >= time)
            or (cell.event_cycle is None and cell.censor_cycle >= time)
            for cell in cells
        )
        events = sum(cell.event_cycle is not None and cell.event_cycle == time for cell in cells)
        if at_risk <= 0:
            continue
        if events:
            survival *= 1.0 - events / at_risk
            if at_risk > events:
                greenwood += events / (at_risk * (at_risk - events))
        if survival <= 0.0:
            lower = upper = 0.0
        elif survival >= 1.0 or greenwood == 0.0:
            lower = upper = 1.0
        else:
            theta = math.log(-math.log(survival))
            se = math.sqrt(greenwood) / abs(math.log(survival))
            lower = math.exp(-math.exp(theta + z * se))
            upper = math.exp(-math.exp(theta - z * se))
        output.append({
            "horizon": float(time), "at_risk": int(at_risk), "events": int(events),
            "survival": float(survival), "lower": float(max(0.0, min(1.0, lower))),
            "upper": float(max(0.0, min(1.0, upper))),
        })
    return output


def _sample_path(cell: CellTrajectory, max_points: int, time_scale: float) -> tuple[np.ndarray, np.ndarray]:
    indices = np.linspace(0, len(cell.cycle) - 1, min(max_points, len(cell.cycle)), dtype=int)
    indices = np.unique(indices)
    return cell.cycle[indices] / time_scale, cell.damage[indices]


def _fit_wiener(
    cells: list[CellTrajectory], registry: Registry,
) -> tuple[dict[str, float], float, bool, str]:
    floor = float(registry.get("wiener.positive_parameter_floor"))
    ceiling = float(registry.get("wiener.positive_parameter_ceiling"))
    beta_low, beta_high = [float(v) for v in registry.get("wiener.clock_exponent_bounds")]
    max_points = int(registry.get("wiener.max_points_per_unit"))
    scale = float(registry.get("wiener.time_scale_cycles"))
    conditions = sorted({cell.condition for cell in cells})
    paths = [_sample_path(cell, max_points, scale) for cell in cells]

    def unpack(x: np.ndarray) -> tuple[dict[str, float], float, float, float]:
        drifts = {condition: float(np.exp(x[i])) for i, condition in enumerate(conditions)}
        sigma, tau, beta_value = [float(np.exp(v)) for v in x[len(conditions):]]
        return drifts, sigma, tau, beta_value

    def objective(x: np.ndarray) -> float:
        drifts, sigma, tau, beta_value = unpack(x)
        total = 0.0
        for cell, (time, damage) in zip(cells, paths):
            lam = np.maximum(time, floor) ** beta_value
            mean = drifts[cell.condition] * lam
            covariance = sigma * sigma * np.minimum.outer(lam, lam) + (tau * tau + floor) * np.eye(len(lam))
            try:
                chol = np.linalg.cholesky(covariance)
                residual = damage - mean
                solved = np.linalg.solve(chol, residual)
                total += 0.5 * (float(solved @ solved) + 2.0 * np.log(np.diag(chol)).sum() + len(lam) * math.log(2.0 * math.pi))
            except np.linalg.LinAlgError:
                return 1e100
        return total

    initial_drifts = []
    for condition in conditions:
        subset = [cell for cell in cells if cell.condition == condition]
        slopes = []
        for cell in subset:
            time, damage = _sample_path(cell, max_points, scale)
            slopes.append(max(floor, float(damage[-1]) / max(float(time[-1]), floor)))
        initial_drifts.append(math.log(min(ceiling, max(floor, float(np.median(slopes))))))
    all_damage = np.concatenate([damage for _, damage in paths])
    sigma0 = max(floor, min(ceiling, float(np.std(all_damage))))
    tau0 = max(floor, min(ceiling, float(np.std(np.diff(all_damage)) / math.sqrt(2.0))))
    x0 = np.asarray(initial_drifts + [math.log(sigma0), math.log(tau0), 0.0], dtype=float)
    bounds = [(math.log(floor), math.log(ceiling)) for _ in conditions]
    bounds += [(math.log(floor), math.log(ceiling)), (math.log(floor), math.log(ceiling)), (math.log(beta_low), math.log(beta_high))]
    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": int(registry.get("wiener.max_iterations")), "ftol": 1e-12})
    drifts, sigma, tau, beta_value = unpack(result.x)
    parameters = {f"mu[{condition}]": value for condition, value in drifts.items()}
    parameters.update({"sigma": sigma, "tau": tau, "beta": beta_value})
    return parameters, float(result.fun), bool(result.success and np.isfinite(result.fun)), str(result.message)


def _first_passage_survival(mu: float, sigma: float, beta_value: float, horizon: float, threshold: float, scale: float) -> float:
    lam = max(horizon / scale, 1e-12) ** beta_value
    root = sigma * math.sqrt(lam)
    a = (mu * lam - threshold) / root
    b = -(mu * lam + threshold) / root
    log_first = float(log_ndtr(a))
    log_second = 2.0 * mu * threshold / (sigma * sigma) + float(log_ndtr(b))
    cdf = float(np.exp(np.logaddexp(log_first, log_second)))
    return max(0.0, min(1.0, 1.0 - cdf))


def run_real(registry: Registry, manifest_path: str, emit: Emit) -> tuple[list[dict], list[dict], dict[str, dict[str, str]]]:
    cells, manifest = load_snl(
        manifest_path,
        baseline_records=int(registry.get("real.capacity_baseline_records")),
        relative_min=float(registry.get("real.capacity_relative_min")),
        relative_max=float(registry.get("real.capacity_relative_max")),
        threshold=float(registry.get("real.capacity_threshold_ratio")),
        window=int(registry.get("real.threshold_rolling_window")),
        persistence=int(registry.get("real.threshold_persistence")),
    )
    summaries: list[dict] = []
    traces: list[dict] = []
    confidence = float(registry.get("real.km_confidence"))
    threshold = float(registry.get("real.capacity_threshold_ratio"))
    min_fit = int(registry.get("real.min_fit_units_per_condition"))
    min_eval = int(registry.get("real.min_evaluation_units_per_condition"))
    by_dataset: dict[str, list[CellTrajectory]] = defaultdict(list)
    for cell in cells:
        by_dataset[cell.dataset].append(cell)
        row = _base("E2", "CELL_EVENT", cell.cell_id, cell.role, cell.dataset)
        row.update({
            "input_hashes": {cell.dataset: cell.input_sha256}, "condition": cell.condition,
            "chemistry": cell.chemistry,
            "replicate": cell.replicate, "temperature_c": cell.temperature_c,
            "soc_window": cell.soc_window, "charge_rate_c": cell.charge_rate_c,
            "discharge_rate_c": cell.discharge_rate_c, "baseline_capacity_ah": cell.baseline_ah,
            "raw_rows": cell.raw_rows, "eligible_rows": cell.eligible_rows,
            "duplicate_cycle_rows": cell.duplicate_cycle_rows,
            "quality_excluded_rows": cell.quality_excluded_rows,
            "time_backward_rows": cell.time_backward_rows,
            "eligible_condition": cell.eligible_condition,
            "event_cycle": cell.event_cycle, "censor_cycle": cell.censor_cycle,
            "event_observed": cell.event_cycle is not None,
            "threshold_ratio": threshold, "identification_route": "POINT",
        })
        emit(row)
    for dataset, dataset_cells in sorted(by_dataset.items()):
        eval_cells = [cell for cell in dataset_cells if cell.role == "EVALUATION" and cell.eligible_condition]
        by_condition: dict[str, list[CellTrajectory]] = defaultdict(list)
        for cell in eval_cells:
            by_condition[cell.condition].append(cell)
        curve = _km(eval_cells, confidence)
        for point in curve:
            row = _base("E2", "KM_CURVE", f"{dataset}:EVALUATION", "EVALUATION_AGGREGATE", dataset)
            row.update({"input_hashes": {dataset: manifest[dataset]["sha256"]}, "condition": "MIXTURE_ELIGIBLE", "threshold_ratio": threshold, "horizon": point["horizon"], "at_risk": point["at_risk"], "events": point["events"], "survival": point["survival"], "lower": point["lower"], "upper": point["upper"], "finite_asset_interval": True})
            emit(row)
        summaries.append({"experiment": "E2", "dataset": dataset, "eligible_evaluation_cells": len(eval_cells), "event_cells": sum(cell.event_cycle is not None for cell in eval_cells), "censored_cells": sum(cell.event_cycle is None for cell in eval_cells), "curve_rows": len(curve), "threshold_semantics": "OBSERVED_OPERATIONAL"})
        for condition, condition_cells in sorted(by_condition.items()):
            condition_curve = _km(condition_cells, confidence)
            for point in condition_curve:
                row = _base("E2", "KM_CONDITION", f"{dataset}:{condition}", "EVALUATION_AGGREGATE", dataset)
                row.update({"input_hashes": {dataset: manifest[dataset]["sha256"]}, "condition": condition, "threshold_ratio": threshold, "horizon": point["horizon"], "at_risk": point["at_risk"], "events": point["events"], "survival": point["survival"], "lower": point["lower"], "upper": point["upper"], "finite_asset_interval": True})
                emit(row)
        fit_cells = [cell for cell in dataset_cells if cell.role == "FIT" and cell.eligible_condition]
        if not fit_cells or not eval_cells:
            summaries.append({"experiment": "E3", "dataset": dataset, "status": "REFUSE", "reason": "NO_ELIGIBLE_ROLE_PAIRS"})
            continue
        try:
            parameters, nll, converged, message = _fit_wiener(fit_cells, registry)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            summaries.append({"experiment": "E3", "dataset": dataset, "status": "REFUSE", "reason": f"FIT_ERROR:{type(exc).__name__}"})
            continue
        if not converged:
            summaries.append({"experiment": "E3", "dataset": dataset, "status": "REFUSE", "reason": "OPTIMIZER_NOT_CONVERGED", "message": message})
            continue
        horizons = sorted({point["horizon"] for point in curve})
        eval_condition_counts = {condition: len(group) for condition, group in by_condition.items() if len([cell for cell in fit_cells if cell.condition == condition]) >= min_fit and len(group) >= min_eval}
        for condition, count in sorted(eval_condition_counts.items()):
            mu = parameters[f"mu[{condition}]"]
            for horizon in horizons:
                survival = _first_passage_survival(mu, parameters["sigma"], parameters["beta"], float(horizon), 1.0 - threshold, float(registry.get("wiener.time_scale_cycles")))
                row = _base("E3", "WIENER_CONDITION", f"{dataset}:{condition}", "EVALUATION_AGGREGATE", dataset)
                row.update({"input_hashes": {dataset: manifest[dataset]["sha256"]}, "condition": condition, "horizon": horizon, "survival": survival, "model_survival": survival, "threshold_distance": 1.0 - threshold, "nll_fit": nll, "converged": converged, "comparator_family": "NONLINEAR_WIENER_MEASUREMENT_ERROR", "parameters": parameters})
                emit(row)
        summaries.append({"experiment": "E3", "dataset": dataset, "status": "VERIFIED_WITHIN_SCOPE", "fit_cells": len(fit_cells), "evaluation_cells": len(eval_cells), "conditions": sorted(eval_condition_counts), "nll_fit": nll, "parameters": parameters})
        traces.append({"experiment": "REAL_DATA", "dataset": dataset, "cell_count": len(dataset_cells), "fit_count": len([cell for cell in dataset_cells if cell.role == "FIT"]), "evaluation_count": len([cell for cell in dataset_cells if cell.role == "EVALUATION"]), "eligible_condition_count": len({cell.condition for cell in dataset_cells if cell.eligible_condition}), "role_rule": registry.get("real.snl_role_rule"), "truth_visible_before_commit": False, "physical_unit_id_hash": hashlib.sha256("\n".join(sorted(cell.cell_id for cell in dataset_cells)).encode()).hexdigest()})
    return summaries, traces, manifest
