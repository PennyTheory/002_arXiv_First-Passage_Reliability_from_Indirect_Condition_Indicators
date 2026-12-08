"""State-space baselines for the controlled joint-identification experiment."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.isotonic import IsotonicRegression
from torch import nn
from torch.nn import functional as F

from drift.joint_observation_state import (
    ObservationCohort, ObservationUnit, UnitPrediction,
    _robust_affine_adaptation,
)


@dataclass(frozen=True)
class BaselineFitResult:
    name: str
    model: object
    validation_rmse: float
    epochs_trained: int


class NonlinearStateSpaceVAE(nn.Module):
    """Amortized monotone latent state with a controlled transition prior."""

    def __init__(
        self, n_train_units: int, control_mean: np.ndarray,
        control_scale: np.ndarray, *, anchored_scale: bool,
        reference_sensitivity: float, hidden_size: int = 24,
    ):
        super().__init__()
        self.anchored_scale = anchored_scale
        self.reference_sensitivity = float(reference_sensitivity)
        self.register_buffer("control_mean", torch.as_tensor(control_mean, dtype=torch.float32))
        self.register_buffer("control_scale", torch.as_tensor(control_scale, dtype=torch.float32))
        input_size = len(control_mean) + 4 + 2  # control, protocol, y, observation mask
        self.encoder = nn.GRU(input_size, hidden_size, batch_first=True)
        self.posterior = nn.Linear(hidden_size, 2)
        self.prior = nn.Sequential(
            nn.Linear(len(control_mean), hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, 2))
        self.protocol_nonreference = nn.Parameter(torch.zeros(3))
        self.train_intercepts = nn.Parameter(torch.full((n_train_units,), 2.0))
        self.train_log_sensitivity = nn.Parameter(
            torch.full((n_train_units,), float(np.log(0.75))))
        self.bridge_quadratic_raw = nn.Parameter(torch.tensor(-1.0))
        self.log_observation_scale = nn.Parameter(torch.tensor(-4.0))

    @property
    def observation_scale(self):
        return F.softplus(self.log_observation_scale) + 1e-4

    @property
    def bridge_quadratic(self):
        return F.softplus(self.bridge_quadratic_raw)

    def protocol_effect(self, protocol):
        effects = torch.cat([
            torch.zeros(1, device=self.protocol_nonreference.device),
            self.protocol_nonreference])
        return effects[protocol.long()]

    def sensitivities(self):
        sensitivity = torch.exp(self.train_log_sensitivity)
        if self.anchored_scale:
            sensitivity = torch.cat([
                torch.as_tensor([self.reference_sensitivity], device=sensitivity.device),
                sensitivity[1:]])
        return sensitivity

    def infer_raw_rate(self, controls, protocols, observations, mask):
        normalized = (controls - self.control_mean) / self.control_scale
        protocol_one_hot = F.one_hot(protocols.long(), 4).float()
        inputs = torch.cat([
            normalized, protocol_one_hot,
            observations[..., None] * mask[..., None], mask[..., None]], dim=-1)
        hidden, _ = self.encoder(inputs)
        posterior_mean, posterior_log_scale = self.posterior(hidden).chunk(2, dim=-1)
        posterior_log_scale = posterior_log_scale.clamp(-5.0, 2.0)
        prior_mean, prior_log_scale = self.prior(normalized).chunk(2, dim=-1)
        prior_log_scale = prior_log_scale.clamp(-5.0, 2.0)
        # At unobserved suffix times the transition prior, not a fabricated y, is used.
        mean = mask[..., None] * posterior_mean + (1.0 - mask[..., None]) * prior_mean
        log_scale = (mask[..., None] * posterior_log_scale
                     + (1.0 - mask[..., None]) * prior_log_scale)
        return mean.squeeze(-1), log_scale.squeeze(-1), prior_mean.squeeze(-1), prior_log_scale.squeeze(-1)

    def latent(self, controls, protocols, observations, mask, sample=True):
        mean, log_scale, prior_mean, prior_log_scale = self.infer_raw_rate(
            controls, protocols, observations, mask)
        raw = mean
        if sample:
            raw = mean + torch.exp(log_scale) * torch.randn_like(mean)
        rate = F.softplus(raw)
        rate = rate.clone()
        rate[..., 0] = 0.0
        return torch.cumsum(rate, dim=-1), (mean, log_scale, prior_mean, prior_log_scale)

    def training_prediction(self, controls, protocols, observations, sample=True):
        mask = torch.ones_like(observations)
        latent, posterior = self.latent(
            controls, protocols, observations, mask, sample=sample)
        state = latent + self.bridge_quadratic * latent.square()
        prediction = (self.train_intercepts[:, None]
                      - self.sensitivities()[:, None] * state
                      + self.protocol_effect(protocols))
        return latent, prediction, posterior


@torch.no_grad()
def predict_vae_unit(
    model: NonlinearStateSpaceVAE, unit: ObservationUnit, *,
    prefix_length: int, controls: np.ndarray | None = None,
    protocols: np.ndarray | None = None, device: str = "cpu",
) -> UnitPrediction:
    model.eval()
    controls_np = unit.controls if controls is None else np.asarray(controls, np.float32)
    protocols_np = unit.protocols if protocols is None else np.asarray(protocols, np.int64)
    observations = torch.as_tensor(unit.observations[None], device=device)
    mask = torch.zeros_like(observations)
    mask[:, :prefix_length] = 1.0
    controls_t = torch.as_tensor(controls_np[None], device=device)
    protocols_t = torch.as_tensor(protocols_np[None], device=device)
    latent, _ = model.latent(
        controls_t, protocols_t, observations, mask, sample=False)
    latent = latent[0]
    state = latent + model.bridge_quadratic * latent.square()
    bridge = model.protocol_effect(protocols_t[0])
    latent_np = latent.cpu().numpy()
    state_np = state.cpu().numpy()
    bridge_np = bridge.cpu().numpy()
    intercept, sensitivity = _robust_affine_adaptation(
        state_np[:prefix_length], unit.observations[:prefix_length] - bridge_np[:prefix_length])
    prediction = intercept - sensitivity * state_np + bridge_np
    return UnitPrediction(
        latent_np, prediction, intercept, sensitivity,
        float(model.observation_scale.cpu()))


def _vae_validation_rmse(model, units, prefix_length, device):
    squared = []
    for unit in units:
        prediction = predict_vae_unit(
            model, unit, prefix_length=prefix_length, device=device)
        squared.extend((unit.observations[prefix_length:]
                       - prediction.observation[prefix_length:]) ** 2)
    return float(np.sqrt(np.mean(squared)))


def fit_nonlinear_state_space_vae(
    cohort: ObservationCohort, *, anchored_scale: bool,
    prefix_fraction: float = 0.20, epochs: int = 1200,
    learning_rate: float = 0.008, validation_every: int = 25,
    patience: int = 15, seed: int = 20260723,
    device: str | None = None,
) -> BaselineFitResult:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    training = cohort.role("train")
    validation = cohort.role("validation")
    controls_np = np.stack([unit.controls for unit in training])
    protocols_np = np.stack([unit.protocols for unit in training])
    observations_np = np.stack([unit.observations for unit in training])
    flat = controls_np.reshape(-1, controls_np.shape[-1])
    control_mean, control_scale = flat.mean(0), flat.std(0)
    control_scale[control_scale < 1e-6] = 1.0
    model = NonlinearStateSpaceVAE(
        len(training), control_mean, control_scale,
        anchored_scale=anchored_scale,
        reference_sensitivity=training[0].true_sensitivity).to(device)
    controls = torch.as_tensor(controls_np, device=device)
    protocols = torch.as_tensor(protocols_np, device=device)
    observations = torch.as_tensor(observations_np, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    prefix_length = max(5, int(round(prefix_fraction * observations.shape[1])))
    best_state, best_validation, stale = deepcopy(model.state_dict()), float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        latent, prediction, posterior = model.training_prediction(
            controls, protocols, observations, sample=True)
        mean, log_scale, prior_mean, prior_log_scale = posterior
        residual = observations - prediction
        scale = model.observation_scale
        reconstruction = (2.5 * torch.log1p(
            residual.square() / (4.0 * scale.square()))).mean() + torch.log(scale)
        variance_ratio = torch.exp(2 * log_scale - 2 * prior_log_scale)
        kl = 0.5 * (
            variance_ratio + (mean - prior_mean).square() * torch.exp(-2 * prior_log_scale)
            - 1.0 + 2 * (prior_log_scale - log_scale)).mean()
        smoothness = torch.diff(torch.diff(latent, dim=1), dim=1).square().mean()
        loss = reconstruction + 0.03 * kl + 0.02 * smoothness
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if epoch % validation_every == 0 or epoch == epochs:
            validation_rmse = _vae_validation_rmse(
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
    return BaselineFitResult(
        "Nonlinear state-space VAE", model, best_validation, epoch)


@dataclass
class GaussianProcessStateSpace:
    regressor: GaussianProcessRegressor
    protocol_effects: np.ndarray
    control_mean: np.ndarray
    control_scale: np.ndarray


def _estimate_protocol_effects(cohort: ObservationCohort) -> np.ndarray:
    training = cohort.role("train")
    n_units = len(training)
    rows, response = [], []
    for index, unit in enumerate(training):
        time = np.linspace(0, 1, len(unit.observations))
        for t, (protocol, y) in enumerate(zip(unit.protocols, unit.observations)):
            row = np.zeros(n_units + 3 + 3)
            row[index] = 1.0
            row[n_units:n_units + 3] = [time[t], time[t] ** 2, time[t] ** 3]
            if protocol > 0:
                row[n_units + 3 + protocol - 1] = 1.0
            rows.append(row)
            response.append(y)
    coefficient = np.linalg.lstsq(np.asarray(rows), np.asarray(response), rcond=None)[0]
    return np.r_[0.0, coefficient[-3:]]


def fit_gp_state_space(cohort: ObservationCohort, *, seed: int = 20260723):
    effects = _estimate_protocol_effects(cohort)
    features, targets = [], []
    all_controls = np.concatenate([unit.controls for unit in cohort.role("train")])
    control_mean, control_scale = all_controls.mean(0), all_controls.std(0)
    control_scale[control_scale < 1e-6] = 1.0
    for unit in cohort.role("train"):
        adjusted = unit.observations - effects[unit.protocols]
        damage = adjusted[0] - adjusted
        latent = IsotonicRegression(increasing=True).fit_transform(
            np.arange(len(damage)), damage)
        latent -= latent[0]
        increments = np.maximum(np.diff(latent), 0.0)
        control = (unit.controls[:-1] - control_mean) / control_scale
        features.append(np.column_stack([control, latent[:-1]]))
        targets.append(increments)
    features = np.concatenate(features)
    targets = np.concatenate(targets)
    if len(features) > 500:
        indices = np.linspace(0, len(features) - 1, 500, dtype=int)
        features, targets = features[indices], targets[indices]
    kernel = (ConstantKernel(0.01, (1e-4, 1.0))
              * Matern(length_scale=np.ones(features.shape[1]), nu=1.5)
              + WhiteKernel(1e-4, (1e-6, 1e-1)))
    regressor = GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, random_state=seed,
        n_restarts_optimizer=0).fit(features, targets)
    return GaussianProcessStateSpace(regressor, effects, control_mean, control_scale)


def predict_gp_state_space(
    model: GaussianProcessStateSpace, unit: ObservationUnit, *, prefix_length: int,
) -> UnitPrediction:
    adjusted = unit.observations[:prefix_length] - model.protocol_effects[unit.protocols[:prefix_length]]
    damage = adjusted[0] - adjusted
    prefix_latent = IsotonicRegression(increasing=True).fit_transform(
        np.arange(prefix_length), damage)
    prefix_latent = np.maximum(prefix_latent - prefix_latent[0], 0.0)
    latent = np.zeros(len(unit.observations))
    latent[:prefix_length] = prefix_latent
    for time in range(prefix_length, len(latent)):
        control = (unit.controls[time - 1] - model.control_mean) / model.control_scale
        feature = np.r_[control, latent[time - 1]][None]
        increment = max(float(model.regressor.predict(feature)[0]), 0.0)
        latent[time] = latent[time - 1] + increment
    bridge = model.protocol_effects[unit.protocols]
    intercept, sensitivity = _robust_affine_adaptation(
        latent[:prefix_length], unit.observations[:prefix_length] - bridge[:prefix_length])
    observation = intercept - sensitivity * latent + bridge
    return UnitPrediction(latent, observation, intercept, sensitivity, float("nan"))


def forced_recent_slope(unit: ObservationUnit, *, prefix_length: int) -> UnitPrediction:
    time = np.arange(prefix_length)
    width = min(8, prefix_length)
    slope, intercept = np.polyfit(time[-width:], unit.observations[:prefix_length][-width:], 1)
    future = intercept + slope * np.arange(len(unit.observations))
    future[:prefix_length] = unit.observations[:prefix_length]
    latent = np.maximum.accumulate(unit.observations[0] - future)
    return UnitPrediction(latent, future, float(intercept), float(max(-slope, 0.0)), float("nan"))
