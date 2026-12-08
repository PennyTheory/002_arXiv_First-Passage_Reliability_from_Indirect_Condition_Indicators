"""Post-unlock end-to-end identification, certificate, and router experiment.

The experiment hides reaction--diffusion latent paths from every estimator.  True
latent states are opened only inside evaluation functions after fitting and
routing.  It writes new T51--T54 and F40--F42 artifacts and never modifies the
locked or historical T49/T50/F39 results.
"""
from __future__ import annotations

import os
import sys
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from drift.identification_certificate import (
    build_identification_certificate, certify_set_geometry,
    combine_set_components, grouped_conformal_radius,
)
from drift.identification_router import OutputMode, audit_protocol_graph
from drift.joint_observation_state import (
    ObservationCohort, build_observation_cohort, fit_joint_state_bridge,
    hide_future_controls, latent_metrics, predict_observation_unit,
    scenario_predictions,
)
from drift.joint_state_baselines import (
    fit_gp_state_space, fit_nonlinear_state_space_vae, forced_recent_slope,
    predict_gp_state_space, predict_vae_unit,
)
from drift.router_baselines import (
    RoutingCase, baseline_decisions, mahalanobis_scores,
    summarize_routing_policy,
)


T51 = os.path.join(C.TAB_DIR, "T51_end_to_end_joint_recovery.xlsx")
T52 = os.path.join(C.TAB_DIR, "T52_computable_identification_certificates.xlsx")
T53 = os.path.join(C.TAB_DIR, "T53_set_decomposition_calibration.xlsx")
T54 = os.path.join(C.TAB_DIR, "T54_router_baseline_comparison.xlsx")
F40 = os.path.join(C.FIG_DIR, "F40_end_to_end_latent_recovery.png")
F41 = os.path.join(C.FIG_DIR, "F41_certificate_router_comparison.png")
F42 = os.path.join(C.FIG_DIR, "F42_set_width_coverage_refusal.png")

PREFIX_FRACTION = 0.20
ALPHA = 0.10
SEED = 20260723
PROVENANCE = "post-unlock controlled experiment; target suffix excluded from fitting and routing"
FULL_ANCHOR_KEY = "connected__distributed_bridge_anchor__quadratic_fixed"


def _key(connected: bool, anchored: bool, quadratic: bool) -> str:
    return (f"{'connected' if connected else 'disconnected'}__"
            f"{'anchored' if anchored else 'unanchored'}__"
            f"{'quadratic' if quadratic else 'affine'}")


def _prefix_length(cohort: ObservationCohort) -> int:
    return int(round(PREFIX_FRACTION * len(cohort.units[0].observations)))


def _predict_all(fit, cohort, *, device: str):
    prefix = _prefix_length(cohort)
    return {
        unit.name: predict_observation_unit(
            fit.model, unit, prefix_length=prefix, device=device)
        for unit in cohort.units
    }


def _legal_protocol_error(model, cohort: ObservationCohort) -> tuple[float, list[dict]]:
    estimated = np.r_[0.0, model.protocol_nonreference.detach().cpu().numpy()]
    truth = np.asarray(cohort.protocol_effects)
    edges = [(unit.name, int(protocol)) for unit in cohort.role("train")
             for protocol in np.unique(unit.protocols)]
    graph = audit_protocol_graph(edges)
    aligned = estimated.copy()
    for component in set(graph.component_by_protocol.values()):
        protocols = [protocol for protocol, value in graph.component_by_protocol.items()
                     if value == component]
        if 0 not in protocols:
            aligned[protocols] += np.mean(truth[protocols] - estimated[protocols])
    rows = [{
        "protocol": int(index), "truth": float(truth[index]),
        "raw_estimate": float(estimated[index]),
        "legally_aligned_estimate": float(aligned[index]),
        "component": int(graph.component_by_protocol[index]),
        "reference_component": graph.component_by_protocol[index]
            == graph.component_by_protocol.get(0),
    } for index in range(4)]
    return float(np.sqrt(np.mean((aligned - truth) ** 2))), rows


def _augmented_design(model, cohort: ObservationCohort, *, device: str) -> np.ndarray:
    units = cohort.role("train")
    n_units = len(units)
    rows = []
    model.eval()
    with torch.no_grad():
        for index, unit in enumerate(units):
            controls = torch.as_tensor(unit.controls[None], device=device)
            latent = model.latent(controls)[0]
            state = model.bridge_state(latent).detach().cpu().numpy()
            for value, protocol in zip(state, unit.protocols):
                row = np.zeros(2 * n_units + 3)
                row[index] = 1.0
                row[n_units + index] = -value
                if protocol > 0:
                    row[2 * n_units + protocol - 1] = 1.0
                rows.append(row)
    return np.asarray(rows)


def _graph_inputs(cohort: ObservationCohort, prefix: int):
    observed = cohort.role("train") + cohort.role("validation") + cohort.role("calibration")
    edges = [(unit.name, int(protocol)) for unit in observed
             for protocol in np.unique(unit.protocols)]
    for unit in cohort.role("target"):
        edges.extend((unit.name, int(protocol))
                     for protocol in np.unique(unit.protocols[:prefix]))
    prefix_edges = [(unit.name, int(protocol)) for unit in observed
                    for protocol in np.unique(unit.protocols[:prefix])]
    target_prefix_edges = prefix_edges + [
        (unit.name, int(protocol)) for unit in cohort.role("target")
        for protocol in np.unique(unit.protocols[:prefix])]
    return edges, {"all_observed": edges, "prefix_only": target_prefix_edges}


def _support_arrays(cohort: ObservationCohort) -> tuple[np.ndarray, np.ndarray]:
    # One row per independent trajectory prevents time-point pseudoreplication.
    source = np.asarray([
        unit.controls[0, :3] for role in ("train", "validation", "calibration")
        for unit in cohort.role(role)])
    target = np.asarray([unit.controls[0, :3] for unit in cohort.role("target")])
    return source, target


def _calibration_radii(fit, cohort, predictions):
    prefix = _prefix_length(cohort)
    pooled_scores, protocol_scores, groups = [], [], []
    for unit in cohort.role("calibration"):
        residual = np.abs(unit.observations - predictions[unit.name].observation)
        pooled_scores.append(float(np.max(residual[prefix:])))
        for protocol in range(4):
            mask = (unit.protocols == protocol) & (np.arange(len(residual)) >= prefix)
            if mask.any():
                protocol_scores.append(float(np.max(residual[mask])))
                groups.append(protocol)
    pooled, pooled_certificate = grouped_conformal_radius(
        pooled_scores, ["pooled"] * len(pooled_scores), "pooled", alpha=ALPHA)
    by_protocol = {}
    for protocol in range(4):
        local, certificate = grouped_conformal_radius(
            protocol_scores, groups, protocol, alpha=ALPHA)
        by_protocol[protocol] = {
            "local_radius": local,
            "local_units": certificate.units,
            "local_finite": certificate.finite_sample_available,
            "used_radius": local if certificate.finite_sample_available else pooled,
            "scope": "protocol-local" if certificate.finite_sample_available else "pooled-fallback",
        }
    return pooled, pooled_certificate, by_protocol


def _structural_radius(
    connected, anchored, quadratic, validation_gap, *, bridge_transition_separated,
) -> float:
    radius = 0.0
    if not bridge_transition_separated:
        radius += 0.25  # bounded bridge--transition reparameterization class
    if not connected:
        radius += 0.25  # declared protocol-component shift bound
    if not anchored:
        radius += 0.50  # declared positive latent-scale identification bound
    if not quadratic:
        radius += max(float(validation_gap), 0.02)
    return radius


def fit_factor_models(device: str):
    cohorts, robust_fits, gaussian_fits, predictions = {}, {}, {}, {}
    for connected in (True, False):
        cohort = build_observation_cohort(connected=connected, seed=SEED)
        for anchored in (True, False):
            for quadratic in (True, False):
                key = _key(connected, anchored, quadratic)
                print("fitting", key, "robust")
                robust = fit_joint_state_bridge(
                    cohort, quadratic_bridge=quadratic,
                    anchored_scale=anchored, robust_likelihood=True,
                    epochs=1800, learning_rate=0.01, patience=30,
                    validation_every=25, seed=SEED, device=device)
                print("fitting", key, "Gaussian")
                gaussian = fit_joint_state_bridge(
                    cohort, quadratic_bridge=quadratic,
                    anchored_scale=anchored, robust_likelihood=False,
                    epochs=1800, learning_rate=0.01, patience=30,
                    validation_every=25, seed=SEED, device=device)
                cohorts[key] = cohort
                robust_fits[key] = robust
                gaussian_fits[key] = gaussian
                predictions[(key, "robust")] = _predict_all(
                    robust, cohort, device=device)
                predictions[(key, "gaussian")] = _predict_all(
                    gaussian, cohort, device=device)
    cohort = build_observation_cohort(connected=True, seed=SEED)
    sensitivities = [unit.true_sensitivity for unit in cohort.role("train")]
    anchored_fits = {}
    for robust_likelihood, label in ((True, "robust"), (False, "gaussian")):
        print("fitting", FULL_ANCHOR_KEY, label)
        anchored_fits[label] = fit_joint_state_bridge(
            cohort, quadratic_bridge=True, anchored_scale=True,
            robust_likelihood=robust_likelihood,
            fixed_bridge_quadratic=cohort.true_bridge_quadratic,
            fixed_sensitivities=sensitivities,
            epochs=2400, learning_rate=0.005, patience=50,
            validation_every=25, seed=SEED, device=device)
    selected_label = min(
        anchored_fits, key=lambda value: anchored_fits[value].validation_rmse)
    cohorts[FULL_ANCHOR_KEY] = cohort
    robust_fits[FULL_ANCHOR_KEY] = anchored_fits[selected_label]
    gaussian_fits[FULL_ANCHOR_KEY] = anchored_fits["gaussian"]
    predictions[(FULL_ANCHOR_KEY, "robust")] = _predict_all(
        anchored_fits[selected_label], cohort, device=device)
    predictions[(FULL_ANCHOR_KEY, "gaussian")] = _predict_all(
        anchored_fits["gaussian"], cohort, device=device)
    return cohorts, robust_fits, gaussian_fits, predictions


def factor_results(cohorts, fits, predictions):
    factor_rows, target_rows, protocol_rows = [], [], []
    for key, cohort in cohorts.items():
        full_anchor = key == FULL_ANCHOR_KEY
        connected = key.startswith("connected__")
        anchored = full_anchor or "__anchored__" in key
        quadratic = full_anchor or key.endswith("quadratic")
        fit = fits[key]
        prefix = _prefix_length(cohort)
        unit_metrics = []
        for unit in cohort.role("target"):
            prediction = predictions[(key, "robust")][unit.name]
            latent = latent_metrics(
                prediction.latent[prefix:], unit.true_latent[prefix:],
                align_scale=not anchored)
            observation_rmse = float(np.sqrt(np.mean(
                (prediction.observation[prefix:] - unit.observations[prefix:]) ** 2)))
            row = {
                "configuration": key, "target": unit.name,
                "connected": connected, "scale_anchored": anchored,
                "correct_quadratic_bridge": quadratic,
                "distributed_bridge_anchor": full_anchor,
                "observation_suffix_RMSE": observation_rmse,
                **latent,
            }
            target_rows.append(row)
            unit_metrics.append(row)
        protocol_rmse, details = _legal_protocol_error(fit.model, cohort)
        for detail in details:
            protocol_rows.append({"configuration": key, **detail})
        factor_rows.append({
            "configuration": key, "connected": connected,
            "scale_anchored": anchored,
            "correct_quadratic_bridge": quadratic,
            "distributed_bridge_anchor": full_anchor,
            "selected_likelihood": (
                "validation-selected robust/Gaussian" if full_anchor else "robust Student-t"),
            "validation_RMSE": fit.validation_rmse,
            "epochs_trained": fit.epochs_trained,
            "mean_observation_suffix_RMSE": np.mean([
                row["observation_suffix_RMSE"] for row in unit_metrics]),
            "mean_latent_RMSE_after_legal_alignment": np.mean([
                row["latent_RMSE"] for row in unit_metrics]),
            "mean_increment_correlation": np.mean([
                row["increment_correlation"] for row in unit_metrics]),
            "protocol_effect_RMSE_after_legal_alignment": protocol_rmse,
            "learned_quadratic": float(fit.model.bridge_quadratic.detach().cpu()),
            "true_quadratic": cohort.true_bridge_quadratic,
        })
    return pd.DataFrame(factor_rows), pd.DataFrame(target_rows), pd.DataFrame(protocol_rows)


def baseline_results(cohort, robust_fit, gaussian_fit, robust_predictions, device):
    prefix = _prefix_length(cohort)
    print("fitting nonlinear state-space VAE baseline")
    vae = fit_nonlinear_state_space_vae(
        cohort, anchored_scale=True, epochs=1800, learning_rate=0.008,
        patience=30, validation_every=25, seed=SEED, device=device)
    print("fitting Gaussian-process state-space baseline")
    gp = fit_gp_state_space(cohort, seed=SEED)
    rows = []
    for unit in cohort.role("target"):
        methods = {
            "Bridge-DRIFT joint robust": robust_predictions[unit.name],
            "Gaussian neural state-space": predict_observation_unit(
                gaussian_fit.model, unit, prefix_length=prefix, device=device),
            "Nonlinear state-space VAE": predict_vae_unit(
                vae.model, unit, prefix_length=prefix, device=device),
            "GP state-space surrogate": predict_gp_state_space(
                gp, unit, prefix_length=prefix),
            "Forced recent-slope point": forced_recent_slope(
                unit, prefix_length=prefix),
        }
        for method, prediction in methods.items():
            latent = latent_metrics(
                prediction.latent[prefix:], unit.true_latent[prefix:],
                align_scale=method not in (
                    "Bridge-DRIFT joint robust", "Gaussian neural state-space"))
            rows.append({
                "method": method, "target": unit.name,
                "observation_suffix_RMSE": float(np.sqrt(np.mean(
                    (prediction.observation[prefix:] - unit.observations[prefix:]) ** 2))),
                **latent,
            })
    frame = pd.DataFrame(rows)
    summary = (frame.groupby("method", as_index=False)
               .agg(mean_observation_suffix_RMSE=("observation_suffix_RMSE", "mean"),
                    mean_latent_RMSE=("latent_RMSE", "mean"),
                    mean_increment_correlation=("increment_correlation", "mean")))
    return frame, summary


def build_certificates(cohorts, fits, predictions, factor_frame, device):
    certificates, calibration_rows, set_rows, request_payload = [], [], [], []
    factor = factor_frame.set_index("configuration")
    for key, cohort in cohorts.items():
        full_anchor = key == FULL_ANCHOR_KEY
        connected = key.startswith("connected__")
        anchored = full_anchor or "__anchored__" in key
        quadratic = full_anchor or key.endswith("quadratic")
        prefix = _prefix_length(cohort)
        fit = fits[key]
        design = _augmented_design(fit.model, cohort, device=device)
        edges, sensitivity_edges = _graph_inputs(cohort, prefix)
        source, target = _support_arrays(cohort)
        current_validation = float(factor.loc[key, "validation_RMSE"])
        if full_anchor:
            relative_gain = np.nan
            bridge_compatible = True
            validation_gap = 0.0
        else:
            alternative_key = _key(connected, anchored, not quadratic)
            alternative_validation = float(factor.loc[alternative_key, "validation_RMSE"])
            relative_gain = ((current_validation - alternative_validation)
                             / max(current_validation, 1e-12))
            bridge_compatible = not (relative_gain > 0.10)
            validation_gap = max(current_validation - alternative_validation, 0.0)
        structure_radius = _structural_radius(
            connected, anchored, quadratic, validation_gap,
            bridge_transition_separated=full_anchor)
        geometry = certify_set_geometry(
            1, bounds=[(-max(structure_radius, 1e-8),
                        max(structure_radius, 1e-8))])
        pooled, pooled_cert, by_protocol = _calibration_radii(
            fit, cohort, predictions[(key, "robust")])
        for protocol, local in by_protocol.items():
            calibration_rows.append({
                "configuration": key, "protocol": protocol,
                "pooled_radius": pooled, "pooled_units": pooled_cert.units,
                **local,
            })
        for control_case, future_known, scenario_declared in (
            ("known_future_controls", True, False),
            ("bounded_future_scenarios", False, True),
            ("unbounded_unknown_future", False, False),
        ):
            certificate_arguments = dict(
                name=f"{key}::{control_case}", edges=edges,
                reference_protocol=0, augmented_design=design,
                source_support=source, target_support=target,
                geometry=geometry, graph_sensitivity_edges=sensitivity_edges,
                state_origin_fixed=True, state_scale_fixed=anchored,
                bridge_family_fixed=True, bridge_compatible=bridge_compatible,
                bridge_transition_separated=full_anchor,
                transition_identified=current_validation <= 0.20,
                future_controls_known=future_known,
                scenario_set_declared=scenario_declared,
                calibration_units=pooled_cert.units, alpha=ALPHA,
                exchangeability_declared=True,
                provenance_status="post-unlock controlled",
                provenance_record=PROVENANCE,
                target_suffix_used_for_routing=False,
                rank_bootstrap_samples=100, seed=SEED)
            certificate = build_identification_certificate(**certificate_arguments)
            rng = np.random.default_rng(SEED + len(certificates))
            stability = Counter()
            for bootstrap_index in range(30):
                bootstrap_arguments = dict(certificate_arguments)
                bootstrap_arguments.update(
                    augmented_design=design[
                        rng.integers(0, len(design), len(design))],
                    source_support=source[
                        rng.integers(0, len(source), len(source))],
                    target_support=target[
                        rng.integers(0, len(target), len(target))],
                    rank_bootstrap_samples=20,
                    seed=SEED + bootstrap_index + 1)
                bootstrap = build_identification_certificate(**bootstrap_arguments)
                stability[bootstrap.route.mode.value] += 1
            raw_mode = certificate.route.mode
            adjusted_mode = raw_mode
            adjusted_reasons = list(certificate.route.reasons)
            adjusted_set_kinds = [kind.value for kind in certificate.route.set_kinds]
            if (raw_mode is OutputMode.POINT
                    and stability[OutputMode.POINT.value] / 30 < 0.90):
                adjusted_mode = OutputMode.SET
                adjusted_reasons.append(
                    "bootstrap POINT stability is below the predeclared 0.90 threshold")
                adjusted_set_kinds = ["ID_SET", "PREDICTION_SET"]
            if control_case == "unbounded_unknown_future":
                oracle = OutputMode.REFUSE
            elif control_case == "known_future_controls" and full_anchor:
                oracle = OutputMode.POINT
            else:
                oracle = OutputMode.SET
            certificates.append({
                "configuration": key, "control_case": control_case,
                "connected": connected, "scale_anchored": anchored,
                "correct_quadratic_bridge": quadratic,
                "distributed_bridge_anchor": full_anchor,
                "oracle_mode": oracle.value,
                "raw_certificate_mode": raw_mode.value,
                "certificate_mode": adjusted_mode.value,
                "bootstrap_POINT_probability": stability["POINT"] / 30,
                "bootstrap_SET_probability": stability["SET"] / 30,
                "bootstrap_REFUSE_probability": stability["REFUSE"] / 30,
                "bootstrap_route_stability": max(stability.values()) / 30,
                "set_kinds": "+".join(adjusted_set_kinds),
                "reasons": " | ".join(adjusted_reasons),
                "graph_components": certificate.graph.n_components,
                "graph_sensitivity_stable": certificate.graph_sensitivity_stable,
                "design_rank": certificate.rank.rank,
                "design_columns": certificate.rank.n_columns,
                "design_condition_number": certificate.rank.condition_number,
                "rank_bootstrap_probability": certificate.rank.bootstrap_full_rank_probability,
                "support_classifier_AUC": certificate.support.classifier_auc,
                "support_distance_ratio": certificate.support.target_to_source_distance_ratio,
                "transition_supported": certificate.support.supported,
                "bridge_validation_relative_alternative_gain": relative_gain,
                "bridge_compatible": bridge_compatible,
                "bridge_transition_separated": full_anchor,
                "set_nonempty": certificate.geometry.nonempty,
                "set_bounded": certificate.geometry.bounded,
                "structural_diameter": certificate.geometry.diameter,
                "calibration_units": certificate.calibration.units,
                "required_calibration_units": certificate.calibration.required_units,
                "finite_sample_calibration": certificate.calibration.finite_sample_available,
                "target_suffix_used_for_routing": False,
            })
            request_payload.append((key, control_case, oracle,
                                    adjusted_mode, structure_radius,
                                    pooled, by_protocol))

            for unit in cohort.role("target"):
                center_prediction = predictions[(key, "robust")][unit.name].observation
                radius = np.asarray([
                    by_protocol[int(protocol)]["used_radius"]
                    for protocol in unit.protocols])
                if control_case == "bounded_future_scenarios":
                    # The realized suffix protocol is unknown at routing time.
                    radius[prefix:] = max(
                        value["used_radius"] for value in by_protocol.values())
                    scenario_lower, scenario_upper = scenario_predictions(
                        fit.model, unit, prefix_length=prefix, device=device)
                    center = 0.5 * (scenario_lower + scenario_upper)
                    scenario_low = scenario_lower - center
                    scenario_high = scenario_upper - center
                else:
                    center = center_prediction
                    scenario_low = np.zeros_like(center)
                    scenario_high = np.zeros_like(center)
                if control_case == "unbounded_unknown_future":
                    lower = upper = np.full_like(center, np.nan)
                    covered = False
                    width = np.nan
                else:
                    lower, upper = combine_set_components(
                        center, identification_lower=-structure_radius,
                        identification_upper=structure_radius,
                        scenario_lower=scenario_low, scenario_upper=scenario_high,
                        prediction_radius=radius)
                    suffix = slice(prefix, None)
                    covered = bool(np.all(
                        (unit.observations[suffix] >= lower[suffix])
                        & (unit.observations[suffix] <= upper[suffix])))
                    width = float(np.mean((upper - lower)[suffix]))
                scale = max(float(np.ptp(unit.observations[prefix:])), 1e-6)
                point_mse = float(np.mean(
                    (center_prediction[prefix:] - unit.observations[prefix:]) ** 2))
                gaussian = predictions[(key, "gaussian")][unit.name].observation
                ensemble_variance = float(np.mean(np.var(
                    np.stack([center_prediction[prefix:], gaussian[prefix:]]), axis=0)))
                set_rows.append({
                    "configuration": key, "control_case": control_case,
                    "target": unit.name, "oracle_mode": oracle.value,
                    "raw_certificate_mode": raw_mode.value,
                    "certificate_mode": adjusted_mode.value,
                    "set_kinds": "+".join(adjusted_set_kinds),
                    "identification_half_width": structure_radius,
                    "mean_scenario_width": float(np.mean(
                        (scenario_high - scenario_low)[prefix:])),
                    "mean_prediction_width": float(np.mean(2 * radius[prefix:])),
                    "combined_mean_width": width,
                    "normalized_combined_width": width / scale if np.isfinite(width) else np.nan,
                    "complete_suffix_covered": covered,
                    "point_squared_error": point_mse,
                    "ensemble_variance": ensemble_variance,
                    "estimated_validation_risk": current_validation ** 2,
                    "conformal_available": pooled_cert.finite_sample_available,
                    "target_suffix_used_for_any_component": False,
                })
    return (pd.DataFrame(certificates), pd.DataFrame(calibration_rows),
            pd.DataFrame(set_rows), request_payload)


def router_comparison(certificates, set_frame, cohorts, predictions):
    source, target = _support_arrays(cohorts[_key(True, True, True)])
    ood_scores, ood_threshold = mahalanobis_scores(source, target)
    target_names = [unit.name for unit in cohorts[_key(True, True, True)].role("target")]
    ood_by_target = dict(zip(target_names, ood_scores))
    primary_key = _key(True, True, True)
    prefix = _prefix_length(cohorts[primary_key])
    validation_variance = []
    for unit in cohorts[primary_key].role("validation"):
        robust = predictions[(primary_key, "robust")][unit.name].observation[prefix:]
        gaussian = predictions[(primary_key, "gaussian")][unit.name].observation[prefix:]
        validation_variance.append(float(np.mean(np.var(
            np.stack([robust, gaussian]), axis=0))))
    ensemble_threshold = float(np.quantile(
        validation_variance, 0.90, method="higher"))
    # Decision loss fixes the tolerable point MSE at refusal cost 0.04.
    risk_threshold = 0.04

    cases = [RoutingCase(
        f"{row.configuration}::{row.control_case}::{row.target}",
        OutputMode(row.oracle_mode), float(row.point_squared_error),
        bool(row.complete_suffix_covered), float(row.normalized_combined_width))
        for row in set_frame.itertuples(index=False)]
    base = baseline_decisions(
        ensemble_variance=set_frame.ensemble_variance,
        ensemble_threshold=ensemble_threshold,
        ood_score=[ood_by_target[name] for name in set_frame.target],
        ood_threshold=ood_threshold,
        conformal_available=set_frame.conformal_available,
        estimated_risk=set_frame.estimated_validation_risk,
        risk_threshold=risk_threshold)
    policies = dict(base)
    policies["Identification certificate"] = tuple(
        OutputMode(value) for value in set_frame.certificate_mode)
    policies["Oracle"] = tuple(case.oracle for case in cases)
    summary = pd.DataFrame([
        summarize_routing_policy(name, cases, decisions)
        for name, decisions in policies.items()])
    details = []
    for name, decisions in policies.items():
        for case, decision in zip(cases, decisions):
            details.append({
                "policy": name, "request": case.name,
                "oracle_mode": case.oracle.value,
                "decision": decision.value,
            })
    thresholds = pd.DataFrame([{
        "ensemble_variance_threshold": ensemble_threshold,
        "mahalanobis_source_only_threshold": ood_threshold,
        "selective_risk_threshold": risk_threshold,
        "selective_risk_threshold_basis": "predeclared squared-error refusal cost",
    }])
    return summary, pd.DataFrame(details), thresholds


def width_curves(set_frame):
    eligible = set_frame[
        (set_frame.oracle_mode == OutputMode.SET.value)
        & np.isfinite(set_frame.normalized_combined_width)].copy()
    maximum = max(float(eligible.normalized_combined_width.max()), 1.0)
    thresholds = np.r_[0.0, np.geomspace(0.05, maximum * 1.05, 30)]
    rows = []
    for threshold in thresholds:
        accepted = eligible.normalized_combined_width <= threshold
        rows.append({
            "maximum_normalized_width": threshold,
            "accepted_fraction": float(accepted.mean()),
            "refusal_fraction": float(1.0 - accepted.mean()),
            "complete_suffix_coverage_among_accepted": float(
                eligible.loc[accepted, "complete_suffix_covered"].mean())
                if accepted.any() else np.nan,
            "mean_width_among_accepted": float(
                eligible.loc[accepted, "normalized_combined_width"].mean())
                if accepted.any() else np.nan,
        })
    return pd.DataFrame(rows)


def plot_results(factor, target, protocol, set_frame, router_summary, router_details, curves,
                 cohorts, predictions):
    plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    key = FULL_ANCHOR_KEY
    cohort = cohorts[key]
    prefix = _prefix_length(cohort)
    unit = cohort.role("target")[0]
    prediction = predictions[(key, "robust")][unit.name]
    axes[0].plot(unit.true_latent, color="black", lw=1.5, label="hidden truth")
    axes[0].plot(prediction.latent, color="#277DA1", lw=1.3, label="joint recovery")
    axes[0].axvline(prefix - 1, color="0.5", ls="--", lw=.8)
    axes[0].set_title("A  End-to-end latent recovery")
    axes[0].set_xlabel("time index")
    axes[0].set_ylabel("latent irreversible state")
    axes[0].legend(frameon=False, fontsize=7)

    ordinary_factor = factor[~factor.distributed_bridge_anchor]
    pivot = ordinary_factor.pivot_table(
        index=["connected", "scale_anchored"], columns="correct_quadratic_bridge",
        values="mean_latent_RMSE_after_legal_alignment")
    values = pivot.to_numpy()
    image = axes[1].imshow(
        values, aspect="auto", cmap="Blues", vmin=0.0,
        vmax=max(float(np.nanmax(values)), 1e-12),
    )
    axes[1].set_xticks(range(len(pivot.columns)),
                      ["affine", "quadratic"])
    axes[1].set_yticks(range(len(pivot.index)),
                      [f"{'conn.' if a else 'disc.'}, {'anch.' if b else 'free'}"
                       for a, b in pivot.index])
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            relative = pivot.iloc[i, j] / max(float(np.nanmax(values)), 1e-12)
            axes[1].text(
                j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center",
                color="white" if relative > .58 else "#17212B",
            )
    axes[1].set_title("B  Legal-gauge latent RMSE")
    fig.colorbar(image, ax=axes[1], fraction=.046, pad=.04)

    subset = protocol[protocol.configuration == key]
    x = np.arange(4)
    axes[2].plot(x, subset.truth, "o-", color="black", label="truth")
    axes[2].plot(x, subset.legally_aligned_estimate, "s--", color="#E76F51",
                 label="estimate")
    axes[2].axhline(0, color="0.75", lw=.7)
    axes[2].set_xticks(x, ["p0", "p1", "p2", "p3"])
    axes[2].set_title("C  Observation-bridge effects")
    axes[2].set_ylabel("protocol effect")
    axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(F40, dpi=600, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    ordered = router_summary.sort_values("decision_regret")
    axes[0].barh(ordered.policy, ordered.decision_regret, color="#4C78A8")
    axes[0].set_xlabel("decision regret relative to oracle")
    axes[0].set_title("A  Router competition")
    detail = router_details[router_details.policy == "Identification certificate"]
    modes = ["POINT", "SET", "REFUSE"]
    matrix = pd.crosstab(detail.oracle_mode, detail.decision).reindex(
        index=modes, columns=modes, fill_value=0)
    axes[1].imshow(matrix, cmap="Blues")
    axes[1].set_xticks(range(3), modes)
    axes[1].set_yticks(range(3), modes)
    axes[1].set_xlabel("certificate route")
    axes[1].set_ylabel("oracle route")
    axes[1].set_title("B  Certificate confusion matrix")
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, int(matrix.iloc[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(F41, dpi=600, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    axes[0].plot(curves.maximum_normalized_width, curves.accepted_fraction,
                 color="#2A9D8F", label="accepted")
    axes[0].plot(curves.maximum_normalized_width, curves.refusal_fraction,
                 color="#E76F51", label="refused")
    axes[0].set_xscale("symlog", linthresh=.05)
    axes[0].set_xlabel("maximum actionable normalized width")
    axes[0].set_ylabel("request fraction")
    axes[0].set_title("A  Width--refusal tradeoff")
    axes[0].legend(frameon=False)
    axes[1].plot(curves.mean_width_among_accepted,
                 curves.complete_suffix_coverage_among_accepted,
                 "o-", ms=3, color="#6A4C93")
    axes[1].axhline(0.90, color="black", ls="--", lw=.8)
    axes[1].set_xlabel("mean normalized width among accepted sets")
    axes[1].set_ylabel("complete-suffix coverage")
    axes[1].set_ylim(0, 1.03)
    axes[1].set_title("B  Width--coverage tradeoff")
    fig.tight_layout()
    fig.savefig(F42, dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cohorts, robust, gaussian, predictions = fit_factor_models(device)
    factor, targets, protocols = factor_results(cohorts, robust, predictions)
    primary_key = _key(True, True, True)
    baseline_detail, baseline_summary = baseline_results(
        cohorts[primary_key], robust[primary_key], gaussian[primary_key],
        predictions[(primary_key, "robust")], device)
    certificates, calibration, sets, _ = build_certificates(
        cohorts, robust, predictions, factor, device)
    router_summary, router_details, thresholds = router_comparison(
        certificates, sets, cohorts, predictions)
    curves = width_curves(sets)
    protocol_record = pd.DataFrame([{
        "status": PROVENANCE,
        "training_units": 8, "validation_units": 2,
        "calibration_units": 9, "target_units": 6,
        "prefix_fraction": PREFIX_FRACTION, "alpha": ALPHA,
        "true_latent_used_by_fit": False,
        "target_suffix_used_by_fit_or_route": False,
        "target_truth_used_only_after_route_for_scoring": True,
        "locked_results_overwritten": False,
        "random_seed": SEED,
    }])
    with pd.ExcelWriter(T51) as writer:
        factor.to_excel(writer, sheet_name="factor_summary", index=False)
        targets.to_excel(writer, sheet_name="target_metrics", index=False)
        protocols.to_excel(writer, sheet_name="protocol_effects", index=False)
        baseline_summary.to_excel(writer, sheet_name="baseline_summary", index=False)
        baseline_detail.to_excel(writer, sheet_name="baseline_targets", index=False)
        protocol_record.to_excel(writer, sheet_name="protocol", index=False)
    with pd.ExcelWriter(T52) as writer:
        certificates.to_excel(writer, sheet_name="certificates", index=False)
        protocol_record.to_excel(writer, sheet_name="provenance", index=False)
    with pd.ExcelWriter(T53) as writer:
        sets.to_excel(writer, sheet_name="set_requests", index=False)
        calibration.to_excel(writer, sheet_name="grouped_calibration", index=False)
        curves.to_excel(writer, sheet_name="width_coverage_curve", index=False)
        protocol_record.to_excel(writer, sheet_name="protocol", index=False)
    with pd.ExcelWriter(T54) as writer:
        router_summary.to_excel(writer, sheet_name="policy_summary", index=False)
        router_details.to_excel(writer, sheet_name="request_decisions", index=False)
        thresholds.to_excel(writer, sheet_name="source_only_thresholds", index=False)
        protocol_record.to_excel(writer, sheet_name="protocol", index=False)
    plot_results(factor, targets, protocols, sets, router_summary, router_details,
                 curves, cohorts, predictions)
    print(factor.to_string(index=False))
    print(baseline_summary.to_string(index=False))
    print(certificates.groupby(["oracle_mode", "certificate_mode"]).size())
    print(router_summary.to_string(index=False))
    for path in (T51, T52, T53, T54, F40, F41, F42):
        print("saved:", path)


if __name__ == "__main__":
    main()
