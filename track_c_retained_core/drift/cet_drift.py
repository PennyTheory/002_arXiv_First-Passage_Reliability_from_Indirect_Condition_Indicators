"""Causal Exposure-Transport DRIFT for monotone battery trajectories."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from drift.battery_hierarchical import early_prefix_indices, _posterior_scale


class _ControlledTransition(nn.Module):
    """Recurrent controlled transition with a sparse non-negative jump head."""

    def __init__(self, n_features, hidden_size=48):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_size), nn.SiLU(),
            nn.LayerNorm(hidden_size),
        )
        self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.base = nn.Linear(hidden_size, 1)
        self.jump_size = nn.Linear(hidden_size, 1)
        self.jump_gate = nn.Linear(hidden_size, 1)

    def forward(self, values):
        encoded = self.encoder(values)[None]
        hidden, _ = self.recurrent(encoded)
        hidden = hidden[0]
        base = torch.nn.functional.softplus(self.base(hidden)).squeeze(-1)
        gate = torch.sigmoid(self.jump_gate(hidden)).squeeze(-1)
        jump = torch.nn.functional.softplus(self.jump_size(hidden)).squeeze(-1)
        return base + gate * jump, gate


@dataclass
class CETPrediction:
    mean: np.ndarray
    members: np.ndarray
    jump_probability: np.ndarray
    anchors: list
    scales: np.ndarray


class CETDriftEnsemble:
    """Cell-balanced ensemble with prefix-only random-effect adaptation.

    This is an empirical-Bayes implementation: ensemble spread is epistemic
    uncertainty, not an exact posterior.
    """

    def __init__(self, seeds=(71, 72, 73), hidden_size=48, epochs=240,
                 patience=30, learning_rate=2e-3, jump_penalty=2e-3,
                 prior_strength=1.0):
        self.seeds = tuple(seeds)
        self.hidden_size = int(hidden_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.learning_rate = float(learning_rate)
        self.jump_penalty = float(jump_penalty)
        self.prior_strength = float(prior_strength)
        self.models = []

    @staticmethod
    def _loss(model, cells, mean, scale):
        losses, gates = [], []
        for cell in cells:
            x = torch.as_tensor((cell["X_cet"] - mean) / scale,
                                dtype=torch.float32)
            target = torch.as_tensor(cell["delta_percent"], dtype=torch.float32)
            increment, gate = model(x)
            # Equal weight per physical cell and cumulative-trajectory fidelity.
            point = torch.mean((torch.log1p(increment) - torch.log1p(target)) ** 2)
            path = torch.mean((torch.cumsum(increment, 0) -
                               torch.cumsum(target, 0)) ** 2)
            losses.append(point + 0.02 * path)
            gates.append(torch.mean(gate))
        return torch.stack(losses).mean(), torch.stack(gates).mean()

    def fit(self, source, validation):
        if not source or not validation:
            raise ValueError("source and validation physical cells are required")
        pooled = np.concatenate([np.asarray(c["X_cet"], float) for c in source])
        self.mean_ = np.median(pooled, axis=0)
        self.scale_ = np.quantile(pooled, .75, axis=0) - np.quantile(pooled, .25, axis=0)
        self.scale_[self.scale_ < 1e-6] = 1.0
        self.models, self.training_audit_ = [], []
        for seed in self.seeds:
            torch.manual_seed(seed)
            model = _ControlledTransition(pooled.shape[1], self.hidden_size)
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate)
            best, best_state, wait = np.inf, None, 0
            for epoch in range(self.epochs):
                model.train()
                loss, gate = self._loss(model, source, self.mean_, self.scale_)
                objective = loss + self.jump_penalty * gate
                optimizer.zero_grad(); objective.backward(); optimizer.step()
                model.eval()
                with torch.no_grad():
                    value, _ = self._loss(model, validation, self.mean_, self.scale_)
                score = float(value)
                if score < best - 1e-7:
                    best, wait = score, 0
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            model.load_state_dict(best_state)
            model.eval(); self.models.append(model)
            self.training_audit_.append({"seed": seed, "validation_loss": best,
                                         "epochs_completed": epoch + 1})
        return self

    def _raw(self, model, cell):
        x = torch.as_tensor((cell["X_cet"] - self.mean_) / self.scale_,
                            dtype=torch.float32)
        with torch.no_grad():
            increment, gate = model(x)
        return increment.numpy(), gate.numpy()

    def predict(self, cell, anchors=None):
        anchors = early_prefix_indices(len(cell["W"])) if anchors is None else anchors
        if not anchors:
            raise ValueError("at least one prefix anchor is required")
        last = max(anchors); states, gates, scales = [], [], []
        truth = np.asarray(cell["W"], float)
        for model in self.models:
            increment, gate = self._raw(model, cell)
            scale, _ = _posterior_scale(
                increment, truth, anchors, np.ones(len(truth)),
                prior_strength=self.prior_strength, lower=.02, upper=20.0)
            estimate = truth.copy()
            estimate[last + 1:] = truth[last] + np.cumsum(
                increment[last + 1:] * scale)
            states.append(np.maximum.accumulate(estimate)); gates.append(gate)
            scales.append(scale)
        states = np.asarray(states)
        return CETPrediction(states.mean(0), states, np.mean(gates, 0),
                             anchors, np.asarray(scales))


class DualTransportGate:
    """Prefix-only support and conditional-residual gates."""

    def fit(self, model, calibration):
        self.model = model
        self.support_scores = np.asarray([self._support(c) for c in calibration])
        residuals = []
        for cell in calibration:
            prediction = model.predict(cell)
            known = [0] + prediction.anchors
            observed = np.diff(np.asarray(cell["W"])[known])
            expected = np.diff(prediction.mean[known])
            residuals.append(float(np.max(np.abs(observed - expected))))
        self.residual_scores = np.asarray(residuals)
        return self

    def _support(self, cell):
        last = max(early_prefix_indices(len(cell["W"])))
        z = (np.asarray(cell["X_cet"][:last + 1]) - self.model.mean_) / self.model.scale_
        return float(np.max(np.sqrt(np.mean(z * z, axis=1))))

    @staticmethod
    def _rank_p(reference, value):
        return (1.0 + float(np.sum(reference >= value))) / (len(reference) + 1.0)

    def evaluate(self, cell):
        prediction = self.model.predict(cell)
        known = [0] + prediction.anchors
        observed = np.diff(np.asarray(cell["W"])[known])
        expected = np.diff(prediction.mean[known])
        residual = float(np.max(np.abs(observed - expected)))
        support_p = self._rank_p(self.support_scores, self._support(cell))
        mechanism_p = self._rank_p(self.residual_scores, residual)
        return {"support_p": support_p, "mechanism_p": mechanism_p,
                "accepted": support_p > .05 and mechanism_p > .05,
                "prediction": prediction}
