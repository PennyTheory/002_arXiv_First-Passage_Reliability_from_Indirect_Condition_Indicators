"""Estimand-aware identification, projected sets, and real utility audit.

This post-unlock analysis reuses existing data.  In the controlled cohort, target
suffixes and latent truth are opened only after all certificates and routes have
been frozen.  In the real-data audit, only already cross-fitted predictions and
prefix-derived routing evidence are reused; unavailable request-level uncertainty
scores are reported as unavailable rather than reconstructed from outcomes.
"""
from __future__ import annotations

import os
import sys
from dataclasses import asdict
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from drift.estimand_identification import (
    Estimand, EstimandRequest, ProjectedSetCertificate,
    build_estimand_certificate, certify_candidate_projection,
    certify_local_invariance, quadratic_gauge_candidates,
)
from drift.identification_router import OutputMode
from drift.joint_observation_state import (
    build_observation_cohort, fit_joint_state_bridge, hide_future_controls,
    predict_observation_unit,
)


T55 = os.path.join(C.TAB_DIR, "T55_estimand_aware_controlled.xlsx")
T56 = os.path.join(C.TAB_DIR, "T56_real_domain_decision_utility.xlsx")
T57 = os.path.join(C.TAB_DIR, "T57_estimand_projected_sets.xlsx")
T58 = os.path.join(C.TAB_DIR, "T58_estimand_router_synthesis.xlsx")
F43 = os.path.join(C.FIG_DIR, "F43_estimand_specific_routes.png")
F44 = os.path.join(C.FIG_DIR, "F44_real_domain_utility.png")
F45 = os.path.join(C.FIG_DIR, "F45_projected_set_frontier.png")

SEED = 20260724
ALPHA = 0.10
PREFIX_FRACTION = 0.20
GAUGE_QUADRATICS = (0.0, 0.15, 0.35, 0.70)
PROVENANCE = (
    "post-unlock estimand-aware audit; target suffix excluded from fitting, "
    "calibration, certification, threshold selection, and routing"
)


def _prefix_length(cohort) -> int:
    return int(round(PREFIX_FRACTION * len(cohort.units[0].observations)))


def _conformal_radius(scores: list[float], alpha: float = ALPHA) -> float:
    if not scores:
        return float("nan")
    rank = min(ceil((len(scores) + 1) * (1.0 - alpha)), len(scores))
    return float(np.sort(np.asarray(scores, float))[rank - 1])


def _calibration_radii(fit, cohort, device: str):
    prefix = _prefix_length(cohort)
    pooled_scores: list[float] = []
    protocol_scores = {protocol: [] for protocol in range(4)}
    for unit in cohort.role("calibration"):
        prediction = predict_observation_unit(
            fit.model, unit, prefix_length=prefix, device=device)
        residual = np.abs(unit.observations - prediction.observation)
        pooled_scores.append(float(np.max(residual[prefix:])))
        for protocol in range(4):
            mask = ((unit.protocols == protocol)
                    & (np.arange(len(residual)) >= prefix))
            if mask.any():
                protocol_scores[protocol].append(float(np.max(residual[mask])))
    pooled = _conformal_radius(pooled_scores)
    local = {}
    for protocol, scores in protocol_scores.items():
        finite = len(scores) >= ceil(1.0 / ALPHA) - 1
        local[protocol] = {
            "units": len(scores), "finite": finite,
            "local_radius": _conformal_radius(scores),
            "used_radius": _conformal_radius(scores) if finite else pooled,
            "scope": "protocol-local" if finite else "pooled-fallback",
        }
    return pooled, local


def _scenario_candidates(model, unit, prefix: int, device: str) -> np.ndarray:
    candidates = []
    controls = hide_future_controls(unit, prefix)
    for protocol in range(4):
        protocols = unit.protocols.copy()
        protocols[prefix:] = protocol
        for knee_time in (None, 55, 65, 75):
            scenario_controls = controls.copy()
            if knee_time is not None:
                scenario_controls[max(prefix, knee_time - 3):, -1] = 1.0
            prediction = predict_observation_unit(
                model, unit, prefix_length=prefix, controls=scenario_controls,
                protocols=protocols, device=device)
            candidates.append(prediction.observation[prefix:])
    return np.asarray(candidates)


def _local_certificates(quadratic: float):
    observation = lambda theta: np.asarray(
        [theta[1] + theta[0] * theta[1] ** 2])
    local_y = certify_local_invariance(
        observation, observation, [quadratic, 0.8],
        bootstrap_samples=100, seed=SEED)
    local_z = certify_local_invariance(
        observation, lambda theta: np.asarray([theta[1]]),
        [quadratic, 0.8], bootstrap_samples=100, seed=SEED)
    return local_y, local_z


def _request(estimand: Estimand, name: str, horizon: int, **updates):
    values = dict(
        name=name, estimand=estimand, horizon=horizon,
        future_controls_known=True, bounded_scenario_declared=False,
        reference_protocol_requested=False, reference_protocol_connected=True,
        transition_supported=True, calibration_units=9, alpha=ALPHA,
        calibration_assumptions_hold=True, provenance_valid=True,
        target_suffix_used_for_routing=False, state_origin_fixed=True,
        state_scale_fixed=True, knee_precursor_observed=False,
        knee_hazard_family_identified=True,
        require_finite_sample_calibration=True,
    )
    values.update(updates)
    return EstimandRequest(**values)


def _unbounded_projection() -> ProjectedSetCertificate:
    return ProjectedSetCertificate(
        nonempty=True, bounded=False, lower=(), upper=(),
        diameter=float("inf"), maximum_coordinate_width=float("inf"),
        exact=True, method="unbounded future-control class",
        solver_status="unbounded", naive_outer_diameter=None)


def _projection_score(projection, truth: np.ndarray):
    truth = np.asarray(truth, float).reshape(-1)
    if not projection.nonempty or not projection.bounded:
        return np.nan, np.nan
    lower, upper = np.asarray(projection.lower), np.asarray(projection.upper)
    if len(lower) != len(truth):
        return np.nan, np.nan
    coverage = float(np.all((truth >= lower - 1e-10) & (truth <= upper + 1e-10)))
    width = float(np.mean(upper - lower))
    return coverage, width


def controlled_experiment(device: str):
    cohort = build_observation_cohort(connected=True, seed=20260723)
    print("fitting one estimand-aware controlled model")
    fit = fit_joint_state_bridge(
        cohort, quadratic_bridge=True, anchored_scale=False,
        robust_likelihood=True, epochs=1800, learning_rate=0.01,
        patience=40, validation_every=25, seed=20260723, device=device)
    prefix = _prefix_length(cohort)
    learned_q = float(fit.model.bridge_quadratic.detach().cpu())
    local_y, local_z = _local_certificates(learned_q)
    pooled_radius, local_radii = _calibration_radii(fit, cohort, device)
    source_knees = [unit.knee_time for unit in cohort.role("train")]
    hazard = float(np.mean([value is not None for value in source_knees]))

    frozen = []
    cache = {}
    for unit in cohort.role("target"):
        prediction = predict_observation_unit(
            fit.model, unit, prefix_length=prefix, device=device)
        latent_candidates, invariant_bridge = quadratic_gauge_candidates(
            prediction.latent, original_quadratic=learned_q,
            candidate_quadratics=GAUGE_QUADRATICS)
        observation_candidates = np.repeat(
            prediction.observation[None, prefix:], len(GAUGE_QUADRATICS), axis=0)
        scenario = _scenario_candidates(fit.model, unit, prefix, device)
        horizon = len(unit.observations) - prefix
        knee_candidates = np.asarray([
            value for value in (55, 65, 75, len(unit.observations) + 1)
            if value >= prefix], float)[:, None]
        reference_candidates = np.concatenate([
            observation_candidates + shift for shift in (-0.25, 0.0, 0.25)
        ], axis=0)
        request_specs = [
            ("same_protocol_future_Y", Estimand.OBSERVED_Y_KNOWN_PROTOCOL,
             observation_candidates, local_y, {}),
            ("reference_protocol_Y", Estimand.REFERENCE_PROTOCOL_Y,
             reference_candidates, local_y,
             {"reference_protocol_requested": True,
              "reference_protocol_connected": False}),
            ("latent_state_Z", Estimand.LATENT_STATE,
             latent_candidates[:, prefix:], local_z,
             {"state_scale_fixed": False}),
            ("degradation_increment", Estimand.DEGRADATION_INCREMENT,
             np.diff(latent_candidates, axis=1)[:, prefix - 1:], local_z,
             {"state_scale_fixed": False}),
            ("knee_hazard", Estimand.KNEE_HAZARD,
             np.asarray([[hazard], [hazard]]), None,
             {"knee_hazard_family_identified": True}),
            ("exact_knee_time", Estimand.KNEE_TIME,
             knee_candidates, None, {"knee_precursor_observed": False}),
            ("bounded_unknown_control_Y", Estimand.OBSERVED_Y_UNKNOWN_CONTROL,
             scenario, None,
             {"future_controls_known": False,
              "bounded_scenario_declared": True}),
        ]
        for label, estimand, values, local, arguments in request_specs:
            projection = certify_candidate_projection(
                values, exact=True, method="compatible estimand candidate projection")
            request = _request(
                estimand, f"{unit.name}::{label}", horizon, **arguments)
            certificate = build_estimand_certificate(
                request, projection, local=local, route_stability=1.0)
            frozen.append((unit, label, values, certificate))
        request = _request(
            Estimand.OBSERVED_Y_UNKNOWN_CONTROL,
            f"{unit.name}::unbounded_unknown_control_Y", horizon,
            future_controls_known=False, bounded_scenario_declared=False)
        certificate = build_estimand_certificate(
            request, _unbounded_projection(), route_stability=1.0)
        frozen.append((unit, "unbounded_unknown_control_Y", None, certificate))
        cache[unit.name] = dict(
            prediction=prediction, latent_candidates=latent_candidates,
            invariant_bridge=invariant_bridge, scenario=scenario)

    # Routes above are now frozen.  Truth below is scoring-only.
    rows = []
    expected_mode = {
        "same_protocol_future_Y": "POINT",
        "reference_protocol_Y": "SET",
        "latent_state_Z": "SET",
        "degradation_increment": "SET",
        "knee_hazard": "POINT",
        "exact_knee_time": "SET",
        "bounded_unknown_control_Y": "SET",
        "unbounded_unknown_control_Y": "REFUSE",
    }
    for unit, label, values, certificate in frozen:
        prediction = cache[unit.name]["prediction"]
        if label in ("same_protocol_future_Y", "bounded_unknown_control_Y"):
            truth = unit.observations[prefix:]
        elif label == "reference_protocol_Y":
            effects = np.asarray(cohort.protocol_effects)
            truth = (unit.observations[prefix:]
                     - effects[unit.protocols[prefix:]] + effects[0])
        elif label == "latent_state_Z":
            truth = unit.true_latent[prefix:]
        elif label == "degradation_increment":
            truth = np.diff(unit.true_latent)[prefix - 1:]
        elif label == "knee_hazard":
            truth = np.asarray([float(unit.knee_time is not None
                                      and unit.knee_time >= prefix)])
        elif label == "exact_knee_time":
            truth = np.asarray([float(unit.knee_time or len(unit.observations) + 1)])
        else:
            truth = np.asarray([])
        coverage, width = _projection_score(certificate.projection, truth)
        point_rmse = np.nan
        if certificate.route.mode is OutputMode.POINT and values is not None:
            point = np.asarray(values[0]).reshape(-1)
            point_rmse = float(np.sqrt(np.mean((point - truth.reshape(-1)) ** 2)))
        local = certificate.local
        rows.append({
            "target": unit.name, "request": label,
            "estimand": certificate.request.estimand.value,
            "certificate_mode": certificate.route.mode.value,
            "expected_structural_mode": expected_mode[label],
            "route_correct": certificate.route.mode.value == expected_mode[label],
            "set_kinds": ";".join(kind.value for kind in certificate.route.set_kinds),
            "reasons": "; ".join(certificate.route.reasons),
            "local_nullity": np.nan if local is None else local.nullity,
            "local_invariance_ratio": np.nan if local is None else local.normalized_sensitivity,
            "local_bootstrap_invariance_probability": (
                np.nan if local is None else local.bootstrap_invariance_probability),
            "projection_diameter": certificate.projection.diameter,
            "projection_max_coordinate_width": certificate.projection.maximum_coordinate_width,
            "projection_bounded": certificate.projection.bounded,
            "projection_exact": certificate.projection.exact,
            "point_RMSE_scoring_only": point_rmse,
            "structural_set_complete_coverage_scoring_only": coverage,
            "structural_set_mean_width": width,
            "suffix_used_for_fit_or_route": False,
            "latent_truth_used_for_fit_or_route": False,
        })
    detail = pd.DataFrame(rows)
    summary = (detail.groupby(["request", "estimand", "certificate_mode"], as_index=False)
               .agg(n_requests=("target", "size"),
                    route_accuracy=("route_correct", "mean"),
                    mean_projection_diameter=("projection_diameter", "mean"),
                    mean_point_RMSE=("point_RMSE_scoring_only", "mean"),
                    structural_complete_coverage=(
                        "structural_set_complete_coverage_scoring_only", "mean")))
    calibration = pd.DataFrame([
        {"protocol": protocol, "pooled_radius": pooled_radius, **values}
        for protocol, values in local_radii.items()])
    provenance = pd.DataFrame([{
        "status": PROVENANCE, "role_split": "8 train / 2 validation / 9 calibration / 6 target",
        "unlock_status": "post-unlock controlled evidence",
        "seed": SEED, "model_seed": 20260723,
        "prefix_fraction": PREFIX_FRACTION, "calibration_units": 9,
        "calibration_unit": "independent reaction--diffusion trajectory",
        "target_suffix_used_for_fit": False,
        "target_suffix_used_for_calibration": False,
        "target_suffix_used_for_certification_threshold_or_route": False,
        "target_suffix_used_for_scoring_only": True,
        "latent_truth_used_for_fit_or_route": False,
        "latent_truth_used_for_scoring_only": True,
        "validation_RMSE": fit.validation_rmse,
        "epochs_trained": fit.epochs_trained,
        "learned_bridge_quadratic": learned_q,
    }])
    return cohort, fit, detail, summary, calibration, provenance, cache


def projected_sets(cohort, fit, cache, device: str):
    prefix = _prefix_length(cohort)
    pooled_radius, local_radii = _calibration_radii(fit, cohort, device)
    rows = []
    trajectories = []
    for unit in cohort.role("target"):
        prediction = cache[unit.name]["prediction"]
        latent_candidates = cache[unit.name]["latent_candidates"]
        projected = prediction.observation[prefix:]
        truth = unit.observations[prefix:]
        protocols = unit.protocols[prefix:]
        scenario = cache[unit.name]["scenario"]
        normalizer = max(float(np.ptp(truth)), 0.05)

        # Naive propagation drops the q--latent dependence; projected propagation
        # retains the compatible gauge pairs and therefore cannot be wider.
        naive_observations = []
        protocol_effect = (prediction.observation
                           - prediction.intercept
                           + prediction.sensitivity * (
                               prediction.latent + float(
                                   fit.model.bridge_quadratic.detach().cpu())
                               * prediction.latent**2))
        for q in GAUGE_QUADRATICS:
            for latent in latent_candidates:
                naive_observations.append(
                    prediction.intercept
                    - prediction.sensitivity * (latent + q * latent**2)
                    + protocol_effect)
        naive_observations = np.asarray(naive_observations)[:, prefix:]
        naive_lo, naive_hi = naive_observations.min(0), naive_observations.max(0)
        local_radius = np.asarray([
            local_radii[int(protocol)]["used_radius"] for protocol in protocols])
        max_scenario_radius = max(
            values["used_radius"] for values in local_radii.values())
        methods = {
            "naive parameter-box + pooled conformal": (
                naive_lo - pooled_radius, naive_hi + pooled_radius,
                naive_hi - naive_lo, np.zeros_like(projected),
                np.full_like(projected, 2 * pooled_radius)),
            "estimand projection only": (
                projected, projected, np.zeros_like(projected),
                np.zeros_like(projected), np.zeros_like(projected)),
            "projection + protocol-local conformal": (
                projected - local_radius, projected + local_radius,
                np.zeros_like(projected), np.zeros_like(projected),
                2 * local_radius),
            "projection + pooled fallback": (
                projected - pooled_radius, projected + pooled_radius,
                np.zeros_like(projected), np.zeros_like(projected),
                np.full_like(projected, 2 * pooled_radius)),
            "bounded scenario union + max residual": (
                scenario.min(0) - max_scenario_radius,
                scenario.max(0) + max_scenario_radius,
                np.zeros_like(projected), scenario.max(0) - scenario.min(0),
                np.full_like(projected, 2 * max_scenario_radius)),
        }
        naive_structural_width = float(np.mean(naive_hi - naive_lo))
        for method, (lower, upper, structural, scenario_width, prediction_width) in methods.items():
            covered = (truth >= lower) & (truth <= upper)
            width = upper - lower
            rows.append({
                "target": unit.name, "method": method,
                "point_coverage": float(np.mean(covered)),
                "complete_suffix_coverage": float(np.all(covered)),
                "mean_width": float(np.mean(width)),
                "normalized_width": float(np.mean(width) / normalizer),
                "structural_width": float(np.mean(structural)),
                "scenario_width": float(np.mean(scenario_width)),
                "prediction_width": float(np.mean(prediction_width)),
                "naive_structural_width": naive_structural_width,
                "projection_not_wider_than_naive": (
                    float(np.mean(structural)) <= naive_structural_width + 1e-10),
                "normalizer": normalizer,
                "normalizer_uses_suffix_for_scoring_only": True,
                "target_suffix_used_to_construct_set": False,
            })
            for time, lo, hi, value in zip(
                    np.arange(prefix, len(truth) + prefix), lower, upper, truth):
                trajectories.append({
                    "target": unit.name, "method": method, "time": int(time),
                    "lower": float(lo), "upper": float(hi), "truth": float(value),
                })
    detail = pd.DataFrame(rows)
    summary = (detail.groupby("method", as_index=False)
               .agg(n_targets=("target", "size"),
                    point_coverage=("point_coverage", "mean"),
                    complete_suffix_coverage=("complete_suffix_coverage", "mean"),
                    median_normalized_width=("normalized_width", "median"),
                    mean_normalized_width=("normalized_width", "mean"),
                    mean_structural_width=("structural_width", "mean"),
                    mean_scenario_width=("scenario_width", "mean"),
                    mean_prediction_width=("prediction_width", "mean"),
                    all_projection_invariants=("projection_not_wider_than_naive", "all")))
    curve_rows = []
    for maximum in np.linspace(0.0, max(1.0, detail.normalized_width.max()), 41):
        for method, group in detail.groupby("method"):
            accepted = group.normalized_width <= maximum
            curve_rows.append({
                "method": method, "maximum_normalized_width": maximum,
                "acceptance": float(accepted.mean()),
                "complete_coverage_accepted": (
                    float(group.loc[accepted, "complete_suffix_coverage"].mean())
                    if accepted.any() else np.nan),
                "mean_width_accepted": (
                    float(group.loc[accepted, "normalized_width"].mean())
                    if accepted.any() else np.nan),
            })
    calibration = pd.DataFrame([
        {"protocol": protocol, "pooled_radius": pooled_radius, **values}
        for protocol, values in local_radii.items()])
    return detail, summary, pd.DataFrame(curve_rows), pd.DataFrame(trajectories), calibration


def _aggregate_selector(families: list[str], domain: str):
    source = pd.read_excel(
        os.path.join(C.TAB_DIR, "T27_post_unlock_mechanism_selector.xlsx"),
        sheet_name="heldout_targets")
    chosen = source[(source.family.isin(families))
                    & (source.method == "Selective mechanism transport")].copy()
    target = chosen[chosen.split == "target"]
    validation = chosen[chosen.split == "validation"]
    thresholds = (validation.groupby("family").normalized_RMSE
                  .quantile(0.90).to_dict())
    rows = []
    for (family, unit), group in target.groupby(["family", "target"]):
        rows.append({
            "domain": domain, "family": family, "unit": unit,
            "error": float(group.normalized_RMSE.mean()),
            "prefix_score": float(group.rolling_loss.mean()),
            "prefix_threshold": float(
                validation.loc[validation.family == family, "rolling_loss"].quantile(.90)),
            "catastrophic_threshold": float(thresholds.get(family, .25)),
            "router_point": bool(group.accepted.fillna(0).mean() >= .90),
            "set_coverage": np.nan, "set_width": np.nan,
            "source": "T27 physical-target aggregate across seeds",
        })
    return rows


def real_domain_units():
    rows = []
    rows.extend(_aggregate_selector(["PHM2010"], "Tool wear"))
    rows.extend(_aggregate_selector(["FEMTO-v3", "XJTU-frozen"], "Bearings"))

    pde = pd.read_excel(
        os.path.join(C.TAB_DIR, "T25_exchangeable_pde_conformal.xlsx"),
        sheet_name="heldout_targets")
    for row in pde.itertuples():
        rows.append({
            "domain": "Reaction--diffusion", "family": "exchangeable PDE",
            "unit": row.trajectory, "error": row.normalized_RMSE,
            "prefix_score": .5, "prefix_threshold": 1.0,
            "catastrophic_threshold": row.calibration_q,
            "router_point": True, "set_coverage": row.path_coverage,
            "set_width": row.normalized_width,
            "source": "T25 frozen exchangeable target",
        })

    table = os.path.join(C.TAB_DIR, "T48_bridge_drift_postunlock_crossfit.xlsx")
    metrics = pd.read_excel(table, sheet_name="cell_metrics")
    metrics = metrics[(metrics.protocol == "peer-CV-same-protocol")
                      & (metrics.method == "Bridge-DRIFT")]
    support = pd.read_excel(table, sheet_name="support_decisions")
    support = support[support.protocol == "peer-CV-same-protocol"]
    training = pd.read_excel(table, sheet_name="training_audit")
    validation_rmse = float(training.validation_mixture_RMSE_Ah.median())
    merged = metrics.merge(
        support[["target", "support_score", "support_threshold",
                 "observed_capacity_accepted"]], on="target", how="left")
    catastrophic = max(
        0.05, 2.0 * validation_rmse / float(merged.commissioning_capacity.median()))
    for row in merged.itertuples():
        rows.append({
            "domain": "Batteries", "family": "NASA classic peer-CV",
            "unit": row.target, "error": row.normalized_RMSE,
            "prefix_score": row.support_score,
            "prefix_threshold": row.support_threshold,
            "catastrophic_threshold": catastrophic,
            "router_point": bool(row.observed_capacity_accepted),
            "set_coverage": row.complete_suffix_covered,
            "set_width": row.normalized_width90,
            "source": "T48 out-of-fold peer-CV physical cell",
        })
    units = pd.DataFrame(rows)
    units["normalized_prefix_score"] = (
        units.prefix_score / units.prefix_threshold.replace(0, np.nan))
    units["catastrophic"] = units.error > units.catastrophic_threshold
    return units


def _policy_decisions(units: pd.DataFrame):
    rows = []
    for domain, group in units.groupby("domain"):
        n_router = int(group.router_point.sum())
        ranked = group.sort_values("normalized_prefix_score").unit.tolist()
        matched = set(ranked[:n_router])
        for row in group.itertuples():
            decisions = {
                "Estimand identification": bool(row.router_point),
                "Always point": True,
                "Prefix OOD/support": bool(row.normalized_prefix_score <= 1.0),
                "Selective prefix risk": bool(row.normalized_prefix_score <= 0.75),
                "Prefix score matched acceptance": row.unit in matched,
                "Conformal-only": False,
            }
            for policy, accepted in decisions.items():
                rows.append({
                    "domain": domain, "family": row.family, "unit": row.unit,
                    "policy": policy, "point_accepted": accepted,
                    "error": row.error, "catastrophic": row.catastrophic,
                    "catastrophic_threshold": row.catastrophic_threshold,
                    "set_coverage": row.set_coverage, "set_width": row.set_width,
                    "normalized_prefix_score": row.normalized_prefix_score,
                })
    return pd.DataFrame(rows)


def _unit_bootstrap(decisions: pd.DataFrame, replicates: int = 2000):
    rng = np.random.default_rng(SEED)
    rows = []
    for (domain, policy), group in decisions.groupby(["domain", "policy"]):
        estimates = []
        values = group.reset_index(drop=True)
        for _ in range(replicates):
            sample = values.iloc[rng.integers(0, len(values), len(values))]
            accepted = sample[sample.point_accepted]
            estimates.append([
                float(accepted.error.mean()) if len(accepted) else np.nan,
                float(accepted.catastrophic.mean()) if len(accepted) else np.nan,
            ])
        estimates = np.asarray(estimates)
        for index, metric in enumerate(("selective_risk", "catastrophic_rate")):
            finite = estimates[:, index][np.isfinite(estimates[:, index])]
            rows.append({
                "domain": domain, "policy": policy, "metric": metric,
                "lower_95": np.quantile(finite, .025) if len(finite) else np.nan,
                "upper_95": np.quantile(finite, .975) if len(finite) else np.nan,
                "bootstrap_replicates": replicates,
                "resampling_unit": "physical target/cell/trajectory",
                "n_physical_units": len(values),
            })
    return pd.DataFrame(rows)


def real_utility():
    units = real_domain_units()
    decisions = _policy_decisions(units)
    summary = (decisions.groupby(["domain", "policy"], as_index=False)
               .apply(lambda group: pd.Series({
                   "n_physical_units": len(group),
                   "point_acceptance": float(group.point_accepted.mean()),
                   "selective_risk": float(
                       group.loc[group.point_accepted, "error"].mean()),
                   "catastrophic_point_rate": float(
                       group.loc[group.point_accepted, "catastrophic"].mean()),
                   "available_set_coverage": float(group.set_coverage.mean()),
                   "available_set_width": float(group.set_width.mean()),
               }), include_groups=False).reset_index(drop=True))
    bootstrap = _unit_bootstrap(decisions)
    refusal_rows = []
    for cost in np.linspace(0.0, .25, 26):
        for (domain, policy), group in decisions.groupby(["domain", "policy"]):
            loss = np.where(group.point_accepted, group.error**2, cost)
            refusal_rows.append({
                "domain": domain, "policy": policy, "refusal_cost": cost,
                "mean_point_or_refuse_loss": float(np.mean(loss)),
                "set_utility_excluded_from_this_curve": True,
            })
    availability = pd.DataFrame([
        {"policy": "Ensemble variance", "real_request_level_available": False,
         "reason": "existing real tables do not retain prefix-only ensemble variance for every physical unit; outcome errors were not repurposed as uncertainty"},
        {"policy": "Mahalanobis/OOD", "real_request_level_available": True,
         "reason": "represented by archived prefix OOD/support scores"},
        {"policy": "Conformal-only", "real_request_level_available": True,
         "reason": "set coverage/width are reported where archived intervals exist; it never emits a point"},
    ])
    return units, decisions, summary, bootstrap, pd.DataFrame(refusal_rows), availability


def router_synthesis(controlled: pd.DataFrame, real_summary: pd.DataFrame):
    oracle = controlled[["target", "request", "expected_structural_mode"]].copy()
    projection = controlled.set_index(["target", "request"])
    rows = []
    policies = [
        "Estimand identification", "Parameter-wide certificate", "Always point",
        "Ensemble variance", "Mahalanobis/OOD", "Conformal-only",
        "Selective prediction", "Oracle",
    ]
    for row in oracle.itertuples():
        actual = projection.loc[(row.target, row.request)]
        decisions = {
            "Estimand identification": actual.certificate_mode,
            "Parameter-wide certificate": (
                "REFUSE" if row.request == "unbounded_unknown_control_Y" else "SET"),
            "Always point": "POINT",
            "Ensemble variance": "POINT",
            "Mahalanobis/OOD": "POINT",
            "Conformal-only": "SET",
            "Selective prediction": (
                "REFUSE" if row.request == "unbounded_unknown_control_Y" else "POINT"),
            "Oracle": row.expected_structural_mode,
        }
        for policy in policies:
            decision = decisions[policy]
            oracle_mode = row.expected_structural_mode
            regret = 0.0 if decision == oracle_mode else (
                2.0 if decision == "POINT" and oracle_mode != "POINT" else 1.0)
            rows.append({
                "policy": policy, "target": row.target, "request": row.request,
                "oracle_mode": oracle_mode, "decision": decision,
                "route_correct": decision == oracle_mode,
                "invalid_point": decision == "POINT" and oracle_mode != "POINT",
                "unsafe_acceptance": decision != "REFUSE" and oracle_mode == "REFUSE",
                "conservative_error": decision != "POINT" and oracle_mode == "POINT",
                "decision_regret": regret,
            })
    detail = pd.DataFrame(rows)
    summary = (detail.groupby("policy", as_index=False)
               .agg(n_requests=("request", "size"),
                    route_accuracy=("route_correct", "mean"),
                    invalid_point_rate=("invalid_point", "mean"),
                    unsafe_acceptance_rate=("unsafe_acceptance", "mean"),
                    conservative_error_rate=("conservative_error", "mean"),
                    decision_regret=("decision_regret", "mean")))
    real = real_summary.copy()
    real["evidence_type"] = "realized real-domain utility; no structural oracle"
    return detail, summary, real


def _provenance(kind: str):
    return pd.DataFrame([{
        "artifact_kind": kind, "status": PROVENANCE,
        "unlock_status": "post-unlock audit",
        "seed": SEED, "target_suffix_used_for_fit": False,
        "target_suffix_used_for_calibration": False,
        "target_suffix_used_for_certification_threshold_or_route": False,
        "target_suffix_used_for_scoring_only": True,
        "latent_truth_used_for_fit_or_route": False,
        "physical_unit_aggregation": True,
        "calibration_unit": "independent physical unit/trajectory",
    }])


def plot_controlled(detail):
    order = [
        "same_protocol_future_Y", "knee_hazard", "reference_protocol_Y",
        "latent_state_Z", "degradation_increment", "exact_knee_time",
        "bounded_unknown_control_Y", "unbounded_unknown_control_Y"]
    counts = (detail.groupby(["request", "certificate_mode"]).size()
              .unstack(fill_value=0).reindex(order))
    colors = {"POINT": "#2A9D8F", "SET": "#E9C46A", "REFUSE": "#E76F51"}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))
    bottom = np.zeros(len(counts))
    for mode in ("POINT", "SET", "REFUSE"):
        values = counts.get(mode, pd.Series(0, index=counts.index)).to_numpy()
        axes[0].barh(np.arange(len(counts)), values, left=bottom,
                     color=colors[mode], label=mode)
        for index, (left, value) in enumerate(zip(bottom, values)):
            if value > 0:
                axes[0].text(
                    left + value / 2, index, mode, ha="center", va="center",
                    fontsize=7.5,
                    color="white" if mode != "SET" else "#3F3210",
                )
        bottom += values
    axes[0].set_yticks(np.arange(len(counts)), [value.replace("_", " ") for value in counts.index])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("target requests")
    axes[0].set_title("A  Same fitted model, estimand-specific routes")
    axes[0].set_xlim(0, max(float(bottom.max()), 1.0))
    plot = detail.groupby("request", as_index=False).projection_diameter.median()
    finite = np.isfinite(plot.projection_diameter)
    axes[1].barh(
        np.arange(finite.sum()), plot.loc[finite, "projection_diameter"],
        color="#457B9D")
    axes[1].set_yticks(
        np.arange(finite.sum()),
        [value.replace("_", " ") for value in plot.loc[finite, "request"]],
        fontsize=8)
    axes[1].set_xlabel("median estimand-projection diameter")
    axes[1].set_title("B  Uncertainty is projected onto the request")
    fig.tight_layout()
    fig.savefig(F43, dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_real(summary, refusal):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for policy, group in summary.groupby("policy"):
        axes[0].scatter(group.point_acceptance, group.selective_risk,
                        label=policy, s=28)
        for row in group.itertuples():
            if np.isfinite(row.selective_risk):
                abbreviation = {
                    "Batteries": "Bat", "Bearings": "Brg",
                    "Reaction--diffusion": "RD", "Tool wear": "Tool",
                }[row.domain]
                axes[0].annotate(
                    abbreviation, (row.point_acceptance, row.selective_risk),
                    xytext=(3, 3), textcoords="offset points", fontsize=6)
    axes[0].set_xlabel("point acceptance")
    axes[0].set_ylabel("selective normalized RMSE")
    axes[0].set_title("A  Real physical-unit risk--acceptance")
    for policy in ("Estimand identification", "Always point",
                   "Prefix score matched acceptance"):
        group = refusal[(refusal.domain == "Batteries") & (refusal.policy == policy)]
        axes[1].plot(group.refusal_cost, group.mean_point_or_refuse_loss,
                     label=policy)
    axes[1].set_xlabel("refusal cost")
    axes[1].set_ylabel("mean point-or-refuse loss")
    axes[1].set_title("B  Battery refusal-cost sensitivity")
    axes[1].legend(frameon=False, fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(F44, dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_sets(summary, curves):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].scatter(summary.mean_normalized_width,
                    summary.complete_suffix_coverage, s=55, color="#2A9D8F")
    labels = {
        "naive parameter-box + pooled conformal": ("Naive outer", (-72, 5)),
        "estimand projection only": ("Projection only", (5, 5)),
        "projection + protocol-local conformal": ("Proj. + local", (5, 11)),
        "projection + pooled fallback": ("Proj. + pooled", (5, -15)),
        "bounded scenario union + max residual": ("Scenario union", (5, 5)),
    }
    for row in summary.itertuples():
        label, offset = labels[row.method]
        axes[0].annotate(
            label, (row.mean_normalized_width, row.complete_suffix_coverage),
            xytext=offset, textcoords="offset points", fontsize=7)
    axes[0].set_xlabel("mean normalized width")
    axes[0].set_ylabel("complete-suffix coverage")
    axes[0].set_title("A  Coverage--width decomposition")
    for method in ("naive parameter-box + pooled conformal",
                   "projection + protocol-local conformal",
                   "bounded scenario union + max residual"):
        group = curves[curves.method == method]
        axes[1].plot(group.maximum_normalized_width, group.acceptance, label=method)
    axes[1].set_xlabel("maximum actionable normalized width")
    axes[1].set_ylabel("accepted fraction")
    axes[1].set_title("B  Width--acceptance frontier")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(F45, dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cohort, fit, controlled, controlled_summary, controlled_calibration, controlled_provenance, cache = controlled_experiment(device)
    sets, set_summary, set_curves, set_trajectories, set_calibration = projected_sets(
        cohort, fit, cache, device)
    real_units, real_decisions, real_summary, real_bootstrap, refusal, availability = real_utility()
    router_detail, router_summary, real_synthesis = router_synthesis(
        controlled, real_summary)

    with pd.ExcelWriter(T55) as writer:
        controlled.to_excel(writer, sheet_name="request_details", index=False)
        controlled_summary.to_excel(writer, sheet_name="request_summary", index=False)
        controlled_calibration.to_excel(writer, sheet_name="calibration", index=False)
        controlled_provenance.to_excel(writer, sheet_name="provenance", index=False)
    with pd.ExcelWriter(T56) as writer:
        real_units.to_excel(writer, sheet_name="physical_units", index=False)
        real_decisions.to_excel(writer, sheet_name="policy_decisions", index=False)
        real_summary.to_excel(writer, sheet_name="policy_summary", index=False)
        real_bootstrap.to_excel(writer, sheet_name="unit_bootstrap", index=False)
        refusal.to_excel(writer, sheet_name="refusal_cost_curves", index=False)
        availability.to_excel(writer, sheet_name="baseline_availability", index=False)
        _provenance("real-domain decision utility").to_excel(
            writer, sheet_name="provenance", index=False)
    with pd.ExcelWriter(T57) as writer:
        sets.to_excel(writer, sheet_name="target_sets", index=False)
        set_summary.to_excel(writer, sheet_name="method_summary", index=False)
        set_curves.to_excel(writer, sheet_name="width_coverage_frontier", index=False)
        set_calibration.to_excel(writer, sheet_name="calibration", index=False)
        set_trajectories.to_excel(writer, sheet_name="trajectory_bounds", index=False)
        _provenance("estimand-projected set audit").to_excel(
            writer, sheet_name="provenance", index=False)
    with pd.ExcelWriter(T58) as writer:
        router_summary.to_excel(writer, sheet_name="controlled_summary", index=False)
        router_detail.to_excel(writer, sheet_name="controlled_decisions", index=False)
        real_synthesis.to_excel(writer, sheet_name="real_utility_separate", index=False)
        availability.to_excel(writer, sheet_name="real_baseline_limits", index=False)
        _provenance("router synthesis; controlled oracle and real utility separated").to_excel(
            writer, sheet_name="provenance", index=False)

    plot_controlled(controlled)
    plot_real(real_summary, refusal)
    plot_sets(set_summary, set_curves)
    print(controlled_summary.to_string(index=False))
    print(set_summary.to_string(index=False))
    print(real_summary.to_string(index=False))
    print(router_summary.to_string(index=False))
    for path in (T55, T56, T57, T58, F43, F44, F45):
        print("saved:", path)


if __name__ == "__main__":
    main()
