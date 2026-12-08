"""End-to-end latent transition and observation-bridge identification.

The estimator receives observations, protocols, controls, and an optional known
reference loading.  Ground-truth latent trajectories are retained only by the
controlled experiment evaluator and never enter ``fit_joint_state_bridge``.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.pde_exchangeable import (
    CALIBRATION_NAMES, TARGET_NAMES, get_exchangeable_dataset,
)


TRAIN_NAMES = CALIBRATION_NAMES[:8]
VALIDATION_NAMES = CALIBRATION_NAMES[8:10]
CALIBRATION_AUDIT_NAMES = CALIBRATION_NAMES[10:19]
JOINT_TARGET_NAMES = TARGET_NAMES


@dataclass(frozen=True)
class ObservationUnit:
    name: str
    role: str
    controls: np.ndarray
    protocols: np.ndarray
    observations: np.ndarray
    true_latent: np.ndarray
    true_sensitivity: float
    true_intercept: float
    knee_time: int | None


@dataclass(frozen=True)
class ObservationCohort:
    units: tuple[ObservationUnit, ...]
    protocol_effects: tuple[float, ...]
    true_bridge_quadratic: float
    connected: bool
    contaminated: bool

    def role(self, value: str) -> tuple[ObservationUnit, ...]:
        return tuple(unit for unit in self.units if unit.role == value)


@dataclass(frozen=True)
class UnitPrediction:
    latent: np.ndarray
    observation: np.ndarray
    intercept: float
    sensitivity: float
    observation_scale: float


@dataclass(frozen=True)
class JointFitResult:
    model: "JointStateBridge"
    validation_rmse: float
    epochs_trained: int
    training_loss: float


def _role(name: str) -> str:
    if name in TRAIN_NAMES:
        return "train"
    if name in VALIDATION_NAMES:
        return "validation"
    if name in CALIBRATION_AUDIT_NAMES:
        return "calibration"
    return "target"


def build_observation_cohort(
    *,
    connected: bool,
    contaminated: bool = True,
    include_knees: bool = True,
    seed: int = 20260723,
) -> ObservationCohort:
    names = TRAIN_NAMES + VALIDATION_NAMES + CALIBRATION_AUDIT_NAMES + JOINT_TARGET_NAMES
    raw = [get_exchangeable_dataset(name) for name in names]
    training_terminals = [
        dataset["W"][-1] - dataset["W"][0]
        for name, dataset in zip(names, raw) if name in TRAIN_NAMES]
    common_scale = float(np.median(training_terminals))
    effects = np.asarray([0.0, -0.18, 0.12, -0.07], float)
    gamma = 0.35
    rng = np.random.default_rng(seed + (0 if connected else 1000))
    units = []
    for index, (name, dataset) in enumerate(zip(names, raw)):
        latent = np.asarray(dataset["W"], float)
        latent = (latent - latent[0]) / common_scale
        n_time = len(latent)
        knee_time = None
        precursor = np.zeros(n_time, float)
        if include_knees and index % 4 == 0:
            knee_time = 58 + 4 * (index % 3)
            jump = 0.10 + 0.02 * (index % 2)
            latent = latent + jump * (np.arange(n_time) >= knee_time)
            precursor[max(0, knee_time - 3):] = 1.0
        parameters = np.asarray(dataset["parameters"], float)
        controls = np.column_stack([
            np.repeat(parameters[None, :], n_time, axis=0),
            np.linspace(0.0, 1.0, n_time), precursor,
        ])
        if connected:
            protocols = (np.arange(n_time) + index) % 4
        else:
            allowed = np.asarray([0, 1]) if index % 2 == 0 else np.asarray([2, 3])
            protocols = allowed[np.arange(n_time) % 2]
        intercept = 2.0 + 0.03 * index
        sensitivity = 0.75 + 0.08 * np.sin(index)
        bridge_state = latent + gamma * latent**2
        noise = rng.standard_t(df=4, size=n_time) * 0.006
        if contaminated:
            contamination = rng.random(n_time) < 0.04
            noise[contamination] -= rng.uniform(0.06, 0.14, contamination.sum())
        observation = intercept - sensitivity * bridge_state + effects[protocols] + noise
        units.append(ObservationUnit(
            name=name, role=_role(name), controls=controls.astype(np.float32),
            protocols=protocols.astype(np.int64),
            observations=observation.astype(np.float32),
            true_latent=latent.astype(np.float32),
            true_sensitivity=float(sensitivity), true_intercept=float(intercept),
            knee_time=knee_time))
    return ObservationCohort(
        units=tuple(units), protocol_effects=tuple(effects),
        true_bridge_quadratic=gamma, connected=connected,
        contaminated=contaminated)


class JointStateBridge(nn.Module):
    def __init__(
        self,
        n_train_units: int,
        control_mean: np.ndarray,
        control_scale: np.ndarray,
        *,
        quadratic_bridge: bool,
        anchored_scale: bool,
        reference_sensitivity: float,
        fixed_bridge_quadratic: float | None = None,
        fixed_sensitivities: Sequence[float] | None = None,
        hidden_size: int = 24,
    ):
        super().__init__()
        self.quadratic_bridge = bool(quadratic_bridge)
        self.anchored_scale = bool(anchored_scale)
        self.reference_sensitivity = float(reference_sensitivity)
        self.fixed_bridge_quadratic = fixed_bridge_quadratic
        self.fixed_sensitivities = fixed_sensitivities is not None
        self.register_buffer("control_mean", torch.as_tensor(control_mean, dtype=torch.float32))
        self.register_buffer("control_scale", torch.as_tensor(control_scale, dtype=torch.float32))
        self.transition = nn.Sequential(
            nn.Linear(len(control_mean), hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        with torch.no_grad():
            self.transition[-1].bias.fill_(-4.5)
            self.transition[-1].weight.mul_(0.1)
        self.protocol_nonreference = nn.Parameter(torch.zeros(3))
        self.train_intercepts = nn.Parameter(torch.full((n_train_units,), 2.0))
        self.train_log_sensitivity = nn.Parameter(
            torch.full((n_train_units,), float(np.log(0.75))))
        fixed_values = (np.zeros(n_train_units) if fixed_sensitivities is None
                        else np.asarray(fixed_sensitivities, float))
        if fixed_values.shape != (n_train_units,):
            raise ValueError("fixed_sensitivities must have one value per training unit")
        self.register_buffer(
            "fixed_sensitivity_tensor",
            torch.as_tensor(fixed_values, dtype=torch.float32))
        if self.quadratic_bridge and fixed_bridge_quadratic is None:
            self.bridge_quadratic_raw = nn.Parameter(torch.tensor(-1.0))
        else:
            self.register_buffer("bridge_quadratic_raw", torch.tensor(-20.0))
        self.register_buffer(
            "fixed_bridge_quadratic_tensor",
            torch.tensor(float(fixed_bridge_quadratic or 0.0)))
        self.log_observation_scale = nn.Parameter(torch.tensor(-4.0))

    @property
    def observation_scale(self) -> torch.Tensor:
        return F.softplus(self.log_observation_scale) + 1e-4

    @property
    def bridge_quadratic(self) -> torch.Tensor:
        if not self.quadratic_bridge:
            return torch.zeros((), device=self.protocol_nonreference.device)
        if self.fixed_bridge_quadratic is not None:
            return self.fixed_bridge_quadratic_tensor
        return F.softplus(self.bridge_quadratic_raw)

    def protocol_effect(self, protocol: torch.Tensor) -> torch.Tensor:
        effects = torch.cat([
            torch.zeros(1, device=self.protocol_nonreference.device),
            self.protocol_nonreference])
        return effects[protocol.long()]

    def latent(self, controls: torch.Tensor) -> torch.Tensor:
        normalized = (controls - self.control_mean) / self.control_scale
        rate = F.softplus(self.transition(normalized).squeeze(-1))
        rate = rate.clone()
        rate[..., 0] = 0.0
        return torch.cumsum(rate, dim=-1)

    def bridge_state(self, latent: torch.Tensor) -> torch.Tensor:
        return latent + self.bridge_quadratic * latent.square()

    def sensitivities(self) -> torch.Tensor:
        if self.fixed_sensitivities:
            return self.fixed_sensitivity_tensor
        sensitivity = torch.exp(self.train_log_sensitivity)
        if self.anchored_scale:
            sensitivity = torch.cat([
                torch.as_tensor([self.reference_sensitivity], device=sensitivity.device),
                sensitivity[1:],
            ])
        return sensitivity

    def training_prediction(
        self, controls: torch.Tensor, protocols: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.latent(controls)
        state = self.bridge_state(latent)
        sensitivity = self.sensitivities()[:, None]
        observation = (self.train_intercepts[:, None] - sensitivity * state
                       + self.protocol_effect(protocols))
        return latent, observation


def _robust_affine_adaptation(
    state: np.ndarray, adjusted_observation: np.ndarray,
    *, sensitivity_bounds: tuple[float, float] = (0.2, 2.0),
    iterations: int = 8,
) -> tuple[float, float]:
    state = np.asarray(state, float)
    adjusted = np.asarray(adjusted_observation, float)
    design = np.column_stack([np.ones(len(state)), -state])
    weights = np.ones(len(state))
    coefficient = np.array([np.median(adjusted), 0.75])
    for _ in range(iterations):
        root = np.sqrt(weights)
        coefficient = np.linalg.lstsq(
            design * root[:, None], adjusted * root, rcond=None)[0]
        coefficient[1] = np.clip(coefficient[1], *sensitivity_bounds)
        residual = adjusted - design @ coefficient
        scale = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 1e-4)
        standardized = np.abs(residual) / (1.5 * scale)
        weights = np.ones_like(standardized)
        outside = standardized > 1.0
        weights[outside] = 1.0 / standardized[outside]
    return float(coefficient[0]), float(coefficient[1])


@torch.no_grad()
def predict_observation_unit(
    model: JointStateBridge,
    unit: ObservationUnit,
    *,
    prefix_length: int,
    controls: np.ndarray | None = None,
    protocols: np.ndarray | None = None,
    adaptation_observations: np.ndarray | None = None,
    device: str = "cpu",
) -> UnitPrediction:
    model.eval()
    control_values = unit.controls if controls is None else np.asarray(controls, np.float32)
    protocol_values = unit.protocols if protocols is None else np.asarray(protocols, np.int64)
    control_tensor = torch.as_tensor(control_values[None], device=device)
    protocol_tensor = torch.as_tensor(protocol_values, device=device)
    latent = model.latent(control_tensor)[0]
    state = model.bridge_state(latent)
    bridge = model.protocol_effect(protocol_tensor)
    latent_np = latent.cpu().numpy()
    state_np = state.cpu().numpy()
    bridge_np = bridge.cpu().numpy()
    observed = (unit.observations if adaptation_observations is None
                else np.asarray(adaptation_observations, float))
    intercept, sensitivity = _robust_affine_adaptation(
        state_np[:prefix_length], observed[:prefix_length] - bridge_np[:prefix_length])
    prediction = intercept - sensitivity * state_np + bridge_np
    return UnitPrediction(
        latent=latent_np, observation=prediction,
        intercept=intercept, sensitivity=sensitivity,
        observation_scale=float(model.observation_scale.cpu()))


def _validation_rmse(
    model: JointStateBridge, units: Iterable[ObservationUnit], prefix_length: int,
    device: str,
) -> float:
    errors = []
    for unit in units:
        prediction = predict_observation_unit(
            model, unit, prefix_length=prefix_length, device=device)
        residual = unit.observations[prefix_length:] - prediction.observation[prefix_length:]
        errors.extend(np.asarray(residual, float) ** 2)
    return float(np.sqrt(np.mean(errors)))


def fit_joint_state_bridge(
    cohort: ObservationCohort,
    *,
    quadratic_bridge: bool,
    anchored_scale: bool,
    robust_likelihood: bool = True,
    fixed_bridge_quadratic: float | None = None,
    fixed_sensitivities: Sequence[float] | None = None,
    prefix_fraction: float = 0.20,
    epochs: int = 1200,
    learning_rate: float = 0.015,
    validation_every: int = 25,
    patience: int = 10,
    seed: int = 20260723,
    device: str | None = None,
) -> JointFitResult:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    training = cohort.role("train")
    validation = cohort.role("validation")
    controls_np = np.stack([unit.controls for unit in training])
    protocols_np = np.stack([unit.protocols for unit in training])
    observations_np = np.stack([unit.observations for unit in training])
    flat_controls = controls_np.reshape(-1, controls_np.shape[-1])
    control_mean = flat_controls.mean(axis=0)
    control_scale = flat_controls.std(axis=0)
    control_scale[control_scale < 1e-6] = 1.0
    model = JointStateBridge(
        len(training), control_mean, control_scale,
        quadratic_bridge=quadratic_bridge,
        anchored_scale=anchored_scale,
        reference_sensitivity=training[0].true_sensitivity,
        fixed_bridge_quadratic=fixed_bridge_quadratic,
        fixed_sensitivities=fixed_sensitivities).to(device)
    controls = torch.as_tensor(controls_np, device=device)
    protocols = torch.as_tensor(protocols_np, device=device)
    observations = torch.as_tensor(observations_np, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_state = deepcopy(model.state_dict())
    best_validation = float("inf")
    stale = 0
    last_loss = float("nan")
    prefix_length = max(5, int(round(prefix_fraction * observations_np.shape[1])))
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        latent, prediction = model.training_prediction(controls, protocols)
        residual = observations - prediction
        scale = model.observation_scale
        if robust_likelihood:
            # Student-t negative log likelihood up to constants, averaged per unit.
            point_loss = 2.5 * torch.log1p(
                residual.square() / (4.0 * scale.square()))
        else:
            point_loss = 0.5 * residual.square() / scale.square()
        loss_observation = point_loss.mean(dim=1).mean() + torch.log(scale)
        rates = torch.diff(latent, dim=1)
        smoothness = torch.diff(rates, dim=1).square().mean()
        sensitivity_prior = (torch.log(model.sensitivities()) - np.log(0.75)).square().mean()
        bridge_prior = model.protocol_nonreference.square().mean()
        loss = (loss_observation + 0.03 * smoothness
                + 2e-4 * sensitivity_prior + 1e-5 * bridge_prior)
        if quadratic_bridge:
            loss = loss + 1e-5 * model.bridge_quadratic.square()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        if epoch % validation_every == 0 or epoch == epochs:
            validation_rmse = _validation_rmse(
                model, validation, prefix_length, device)
            if validation_rmse < best_validation - 1e-5:
                best_validation = validation_rmse
                best_state = deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return JointFitResult(
        model=model, validation_rmse=best_validation,
        epochs_trained=epoch, training_loss=last_loss)


def align_positive_scale(
    predicted: Sequence[float], truth: Sequence[float],
) -> tuple[np.ndarray, float]:
    predicted = np.asarray(predicted, float)
    truth = np.asarray(truth, float)
    denominator = float(predicted @ predicted)
    scale = max(float(predicted @ truth) / max(denominator, 1e-12), 0.0)
    return predicted * scale, scale


def latent_metrics(
    predicted: Sequence[float], truth: Sequence[float], *, align_scale: bool,
) -> dict[str, float]:
    predicted = np.asarray(predicted, float)
    truth = np.asarray(truth, float)
    if align_scale:
        evaluated, scale = align_positive_scale(predicted, truth)
    else:
        evaluated, scale = predicted, 1.0
    rmse = float(np.sqrt(np.mean((evaluated - truth) ** 2)))
    delta_predicted = np.diff(evaluated)
    delta_truth = np.diff(truth)
    if np.std(delta_predicted) < 1e-10 or np.std(delta_truth) < 1e-10:
        correlation = float(np.allclose(
            delta_predicted, delta_truth, rtol=1e-5, atol=1e-8))
    else:
        correlation = float(np.corrcoef(delta_predicted, delta_truth)[0, 1])
    return {"latent_RMSE": rmse, "increment_correlation": correlation,
            "alignment_scale": float(scale)}


def hide_future_controls(unit: ObservationUnit, prefix_length: int) -> np.ndarray:
    controls = unit.controls.copy()
    controls[prefix_length:, -1] = 0.0
    return controls


def scenario_predictions(
    model: JointStateBridge,
    unit: ObservationUnit,
    *,
    prefix_length: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = []
    base_controls = hide_future_controls(unit, prefix_length)
    knee_times = (None, 55, 65, 75)
    for protocol in range(4):
        protocols = unit.protocols.copy()
        protocols[prefix_length:] = protocol
        for knee_time in knee_times:
            controls = base_controls.copy()
            if knee_time is not None:
                controls[max(prefix_length, knee_time - 3):, -1] = 1.0
            result = predict_observation_unit(
                model, unit, prefix_length=prefix_length,
                controls=controls, protocols=protocols, device=device)
            predictions.append(result.observation)
    stacked = np.stack(predictions)
    return stacked.min(axis=0), stacked.max(axis=0)
