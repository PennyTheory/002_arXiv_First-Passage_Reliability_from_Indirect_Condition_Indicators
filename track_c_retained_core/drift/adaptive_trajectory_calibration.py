"""Prefix-adaptive dynamics and physical-trajectory CV+ calibration.

The functions in this module never require a target suffix to fit adaptation
parameters or construct target bands.  Suffix outcomes enter only as OOF
calibration responses for physical units excluded from the corresponding base and
meta models, or as final post-route evaluation responses.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import floor
from typing import Iterable, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from drift.joint_observation_state import (
    JointStateBridge, ObservationUnit, _robust_affine_adaptation,
)


@dataclass(frozen=True)
class RateAdaptationPrior:
    mean_log_scale: float = 0.0
    sd_log_scale: float = 0.35
    mean_warp: float = 0.0
    sd_warp: float = 0.50
    source_units: int = 0


@dataclass(frozen=True)
class AdaptivePrediction:
    latent: np.ndarray
    observation: np.ndarray
    intercept: float
    sensitivity: float
    log_rate_scale: float
    rate_warp: float
    prefix_rmse: float
    prefix_bias: float
    prefix_slope: float


@dataclass(frozen=True)
class CalibrationRecord:
    name: str
    fold: int
    features: np.ndarray
    truth: np.ndarray
    center: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    scenario_lower: np.ndarray
    scenario_upper: np.ndarray
    prefix_scale: float
    suffix_start: int


@dataclass(frozen=True)
class CrossFittedMetaPrediction:
    bias: np.ndarray
    scale: np.ndarray
    predicted_difficulty: float
    support_min: float
    support_max: float


@dataclass(frozen=True)
class CVPlusBand:
    lower: np.ndarray
    upper: np.ndarray
    structural_lower: np.ndarray
    structural_upper: np.ndarray
    scenario_lower: np.ndarray
    scenario_upper: np.ndarray
    calibration_scores: np.ndarray
    tail_rank: int
    alpha: float


def _base_latent(model: JointStateBridge, controls: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        tensor = torch.as_tensor(np.asarray(controls, np.float32)[None], device=device)
        return model.latent(tensor)[0].detach().cpu().numpy().astype(float)


def _warped_latent(base_latent: np.ndarray, log_scale: float, warp: float) -> np.ndarray:
    base = np.asarray(base_latent, float)
    increments = np.diff(base, prepend=base[0])
    horizon = np.linspace(0.0, 1.0, len(base))
    multiplier = np.exp(float(log_scale) + float(warp) * horizon)
    adjusted = np.cumsum(increments * multiplier)
    adjusted -= adjusted[0]
    return adjusted


def _observation_from_latent(
    model: JointStateBridge,
    latent: np.ndarray,
    protocols: np.ndarray,
    observed_prefix: np.ndarray,
    fit_length: int,
) -> tuple[np.ndarray, float, float]:
    q = float(model.bridge_quadratic.detach().cpu())
    state = latent + q * np.square(latent)
    effects = np.r_[0.0, model.protocol_nonreference.detach().cpu().numpy()]
    bridge = effects[np.asarray(protocols, int)]
    intercept, sensitivity = _robust_affine_adaptation(
        state[:fit_length],
        np.asarray(observed_prefix, float)[:fit_length] - bridge[:fit_length])
    prediction = intercept - sensitivity * state + bridge
    return prediction, intercept, sensitivity


def adapt_prefix_dynamics(
    model: JointStateBridge,
    unit: ObservationUnit,
    *,
    prefix_length: int,
    prior: RateAdaptationPrior,
    mode: str,
    prior_strength: float,
    controls: np.ndarray | None = None,
    protocols: np.ndarray | None = None,
    adaptation_observations: np.ndarray | None = None,
    device: str = "cpu",
) -> AdaptivePrediction:
    """Estimate rate scale/time warp from the observed prefix only."""
    if mode not in {"none", "scale", "scale_warp"}:
        raise ValueError("mode must be none, scale, or scale_warp")
    control_values = unit.controls if controls is None else np.asarray(controls, np.float32)
    protocol_values = unit.protocols if protocols is None else np.asarray(protocols, np.int64)
    observations = (unit.observations if adaptation_observations is None
                    else np.asarray(adaptation_observations, float))
    if prefix_length < 5 or prefix_length > len(observations):
        raise ValueError("invalid prefix length")
    base = _base_latent(model, control_values, device)

    dimensions = 0 if mode == "none" else (1 if mode == "scale" else 2)

    def unpack(values: Sequence[float]) -> tuple[float, float]:
        if dimensions == 0:
            return 0.0, 0.0
        if dimensions == 1:
            return float(values[0]), 0.0
        return float(values[0]), float(values[1])

    def objective(values: np.ndarray) -> float:
        log_scale, warp = unpack(values)
        latent = _warped_latent(base, log_scale, warp)
        prediction, _, _ = _observation_from_latent(
            model, latent, protocol_values, observations, prefix_length)
        residual = observations[:prefix_length] - prediction[:prefix_length]
        robust = np.mean(np.sqrt(np.square(residual) + 1e-4) - 1e-2)
        penalty = 0.0
        if dimensions >= 1:
            penalty += np.square(
                (log_scale - prior.mean_log_scale) / max(prior.sd_log_scale, 1e-3))
        if dimensions == 2:
            penalty += np.square(
                (warp - prior.mean_warp) / max(prior.sd_warp, 1e-3))
        return float(robust + float(prior_strength) * penalty / prefix_length)

    if dimensions:
        initial = np.asarray([
            prior.mean_log_scale,
            *([prior.mean_warp] if dimensions == 2 else []),
        ])
        bounds = [(-1.25, 1.25)] + ([(-1.50, 1.50)] if dimensions == 2 else [])
        result = minimize(objective, initial, method="L-BFGS-B", bounds=bounds)
        values = result.x if result.success and np.isfinite(result.fun) else initial
    else:
        values = np.asarray([])
    log_scale, warp = unpack(values)
    latent = _warped_latent(base, log_scale, warp)
    prediction, intercept, sensitivity = _observation_from_latent(
        model, latent, protocol_values, observations, prefix_length)
    residual = observations[:prefix_length] - prediction[:prefix_length]
    time = np.linspace(-0.5, 0.5, prefix_length)
    slope = float(np.linalg.lstsq(
        np.column_stack([np.ones(prefix_length), time]), residual, rcond=None)[0][1])
    return AdaptivePrediction(
        latent=latent, observation=prediction,
        intercept=float(intercept), sensitivity=float(sensitivity),
        log_rate_scale=log_scale, rate_warp=warp,
        prefix_rmse=float(np.sqrt(np.mean(np.square(residual)))),
        prefix_bias=float(np.mean(residual)), prefix_slope=slope)


def learn_rate_prior(
    model: JointStateBridge,
    units: Iterable[ObservationUnit],
    *,
    mode: str,
    device: str,
) -> RateAdaptationPrior:
    """Learn an empirical-Bayes adaptation prior from source outcomes only."""
    units = tuple(units)
    if mode == "none" or not units:
        return RateAdaptationPrior(source_units=len(units))
    generic = RateAdaptationPrior(sd_log_scale=1.0, sd_warp=1.0)
    parameters = []
    for unit in units:
        fit = adapt_prefix_dynamics(
            model, unit, prefix_length=len(unit.observations), prior=generic,
            mode=mode, prior_strength=0.01, device=device)
        parameters.append((fit.log_rate_scale, fit.rate_warp))
    values = np.asarray(parameters)
    return RateAdaptationPrior(
        mean_log_scale=float(np.mean(values[:, 0])),
        sd_log_scale=max(float(np.std(values[:, 0], ddof=1)) if len(values) > 1 else 0.0, 0.25),
        mean_warp=float(np.mean(values[:, 1])),
        sd_warp=max(float(np.std(values[:, 1], ddof=1)) if len(values) > 1 else 0.0, 0.35),
        source_units=len(units))


def prefix_features(
    unit: ObservationUnit,
    predictions: Sequence[AdaptivePrediction],
    *,
    prefix_length: int,
    source_controls: np.ndarray,
) -> np.ndarray:
    """Prefix-only features for bias/difficulty and refusal models."""
    stacked = np.stack([prediction.observation for prediction in predictions])
    center = np.mean(stacked, axis=0)
    residual = np.asarray(unit.observations[:prefix_length], float) - center[:prefix_length]
    time = np.linspace(-0.5, 0.5, prefix_length)
    slope = np.linalg.lstsq(
        np.column_stack([np.ones(prefix_length), time]), residual, rcond=None)[0][1]
    mad = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    target_control = np.asarray(unit.controls[0, :3], float)
    source = np.asarray(source_controls, float)
    location = source.mean(0)
    scale = source.std(0)
    scale[scale < 1e-6] = 1.0
    support_distance = float(np.min(np.linalg.norm(
        (source - target_control) / scale, axis=1)))
    prefix_span = float(np.ptp(unit.observations[:prefix_length]))
    predicted_change = float(center[-1] - center[prefix_length - 1])
    spread = np.ptp(stacked, axis=0)
    return np.asarray([
        float(np.sqrt(np.mean(np.square(residual)))),
        float(np.mean(residual)), float(slope), float(mad), prefix_span,
        predicted_change, float(np.mean(spread[prefix_length:])),
        float(np.max(spread[prefix_length:])), support_distance,
        float(np.mean([p.log_rate_scale for p in predictions])),
        float(np.mean([p.rate_warp for p in predictions])),
    ], float)


class BiasDifficultyShapeModel:
    """Low-dimensional meta-model fitted on independent OOF trajectories."""

    def __init__(self, ridge_alpha: float = 5.0):
        self.ridge_alpha = float(ridge_alpha)
        self.scaler = StandardScaler()
        self.bias_model = Ridge(alpha=self.ridge_alpha)
        self.difficulty_model = Ridge(alpha=self.ridge_alpha)
        self.shape_horizon_: np.ndarray | None = None
        self.shape_values_: np.ndarray | None = None
        self.difficulty_min_: float | None = None
        self.difficulty_max_: float | None = None

    @staticmethod
    def _suffix(record: CalibrationRecord):
        start = int(record.suffix_start)
        return (
            np.asarray(record.truth[start:], float),
            np.asarray(record.center[start:], float),
            np.asarray(record.lower[start:], float),
            np.asarray(record.upper[start:], float),
        )

    def fit(self, records: Sequence[CalibrationRecord]):
        if len(records) < 4:
            raise ValueError("at least four independent records are required")
        features = np.stack([record.features for record in records])
        scaled = self.scaler.fit_transform(features)
        coefficients, difficulties, normalized_profiles = [], [], []
        common_grid = np.linspace(0.0, 1.0, 80)
        for record in records:
            truth, center, _, _ = self._suffix(record)
            residual = truth - center
            horizon = np.linspace(0.0, 1.0, len(residual))
            design = np.column_stack([np.ones(len(horizon)), horizon, horizon**2])
            coefficient = np.linalg.lstsq(design, residual, rcond=None)[0]
            coefficients.append(coefficient)
            maximum = max(float(np.max(np.abs(residual))), 1e-4)
            difficulties.append(maximum)
            detrended = np.abs(residual - design @ coefficient) / maximum
            normalized_profiles.append(np.interp(common_grid, horizon, detrended))
        difficulties = np.asarray(difficulties)
        self.bias_model.fit(scaled, np.asarray(coefficients))
        self.difficulty_model.fit(scaled, np.log(difficulties))
        profile = np.median(np.stack(normalized_profiles), axis=0)
        # A nondecreasing envelope allocates width toward the observed late-horizon
        # growth while retaining a floor for early contamination.
        profile = np.maximum.accumulate(np.maximum(profile, 0.15))
        profile /= max(float(np.max(profile)), 1e-6)
        self.shape_horizon_ = common_grid
        self.shape_values_ = profile
        self.difficulty_min_ = float(np.quantile(difficulties, 0.05))
        self.difficulty_max_ = float(np.quantile(difficulties, 0.95))
        return self

    def predict(self, features: Sequence[float], horizon_length: int) -> CrossFittedMetaPrediction:
        if self.shape_horizon_ is None:
            raise RuntimeError("meta-model is not fitted")
        scaled = self.scaler.transform(np.asarray(features, float).reshape(1, -1))
        coefficient = self.bias_model.predict(scaled)[0]
        horizon = np.linspace(0.0, 1.0, int(horizon_length))
        bias = coefficient[0] + coefficient[1] * horizon + coefficient[2] * horizon**2
        raw = float(np.exp(self.difficulty_model.predict(scaled)[0]))
        lower = max(0.5 * self.difficulty_min_, 1e-4)
        upper = max(2.0 * self.difficulty_max_, lower)
        difficulty = float(np.clip(raw, lower, upper))
        shape = np.interp(horizon, self.shape_horizon_, self.shape_values_)
        scale = np.maximum(difficulty * shape, 1e-4)
        return CrossFittedMetaPrediction(
            bias=bias, scale=scale, predicted_difficulty=difficulty,
            support_min=lower, support_max=upper)


def trajectory_nonconformity(
    truth: Sequence[float], lower: Sequence[float], upper: Sequence[float],
    scale: Sequence[float],
) -> float:
    truth = np.asarray(truth, float)
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    scale = np.maximum(np.asarray(scale, float), 1e-8)
    if not (truth.shape == lower.shape == upper.shape == scale.shape):
        raise ValueError("truth, bounds, and scale must have equal shapes")
    miss = np.maximum.reduce([lower - truth, truth - upper, np.zeros_like(truth)])
    return float(np.max(miss / scale))


def strict_cvplus_band(
    candidate_lower: Sequence[Sequence[float]],
    candidate_upper: Sequence[Sequence[float]],
    *,
    structural_lower: Sequence[Sequence[float]],
    structural_upper: Sequence[Sequence[float]],
    scenario_lower: Sequence[Sequence[float]],
    scenario_upper: Sequence[Sequence[float]],
    calibration_scores: Sequence[float],
    alpha: float = 0.10,
) -> CVPlusBand:
    """Two-sided CV+ order statistics with alpha/2 in each trajectory tail."""
    lower = np.asarray(candidate_lower, float)
    upper = np.asarray(candidate_upper, float)
    if lower.shape != upper.shape or lower.ndim != 2 or len(lower) < 2:
        raise ValueError("candidate bounds must be equal nontrivial matrices")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0,1)")
    n = len(lower)
    tail_rank = max(1, floor((n + 1) * alpha / 2.0))
    final_lower = np.sort(lower, axis=0)[tail_rank - 1]
    final_upper = np.sort(upper, axis=0)[n - tail_rank]
    return CVPlusBand(
        lower=final_lower, upper=final_upper,
        structural_lower=np.min(np.asarray(structural_lower, float), axis=0),
        structural_upper=np.max(np.asarray(structural_upper, float), axis=0),
        scenario_lower=np.min(np.asarray(scenario_lower, float), axis=0),
        scenario_upper=np.max(np.asarray(scenario_upper, float), axis=0),
        calibration_scores=np.asarray(calibration_scores, float),
        tail_rank=tail_rank, alpha=float(alpha))


def select_width_threshold(
    widths: Sequence[float], covered: Sequence[bool],
    *, minimum_coverage: float = 0.90, minimum_acceptance: float = 0.50,
) -> tuple[float | None, list[dict]]:
    """Select a source-only action threshold and return its full frontier."""
    widths = np.asarray(widths, float)
    covered = np.asarray(covered, bool)
    candidates = np.unique(np.r_[0.0, widths, np.inf])
    rows, selected = [], None
    for threshold in candidates:
        accepted = widths <= threshold
        acceptance = float(np.mean(accepted))
        coverage = float(np.mean(covered[accepted])) if accepted.any() else np.nan
        rows.append({
            "maximum_prefix_normalized_width": float(threshold),
            "acceptance": acceptance, "complete_coverage_accepted": coverage,
            "n_accepted": int(accepted.sum()), "n_units": len(widths),
        })
        if (selected is None and acceptance >= minimum_acceptance
                and np.isfinite(coverage) and coverage >= minimum_coverage):
            selected = float(threshold)
    return selected, rows
