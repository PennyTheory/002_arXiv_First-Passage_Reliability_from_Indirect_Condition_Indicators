"""Observation--degradation disentangled Bridge-DRIFT.

The latent degradation state is monotone.  Observed capacity is not: a signed
protocol bridge represents reversible temperature/load effects, while a robust
Student-t loss prevents isolated low capacities from becoming permanent damage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from torch import nn

from data.battery_bridge import bridge_design, reference_protocol
from drift.battery_hierarchical import early_prefix_indices


def _inverse_softplus(value):
    return float(np.log(np.expm1(float(value))))


class _Transition(nn.Module):
    def __init__(self, n_features, hidden_size=32, initial_rate=0.003):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_size), nn.SiLU(),
            nn.LayerNorm(hidden_size),
        )
        self.recurrent = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.base = nn.Linear(hidden_size, 1)
        self.jump_size = nn.Linear(hidden_size, 1)
        self.jump_gate = nn.Linear(hidden_size, 1)
        initial_rate = max(float(initial_rate), 1e-5)
        nn.init.constant_(self.base.bias, _inverse_softplus(initial_rate))
        nn.init.constant_(self.jump_size.bias,
                          _inverse_softplus(max(initial_rate / 2.0, 1e-5)))
        nn.init.constant_(self.jump_gate.bias, -3.0)

    def forward(self, values):
        hidden, _ = self.recurrent(self.encoder(values)[None])
        hidden = hidden[0]
        base = torch.nn.functional.softplus(self.base(hidden)).squeeze(-1)
        gate = torch.sigmoid(self.jump_gate(hidden)).squeeze(-1)
        jump = torch.nn.functional.softplus(self.jump_size(hidden)).squeeze(-1)
        rate = base + gate * jump
        # The first diagnostic defines latent state zero, not an aging interval.
        return torch.cat([rate[:1] * 0.0, rate[1:]]), gate


class _ProtocolBridge(nn.Module):
    """Signed physics bridge; cutoff is set-valued rather than point-fitted."""

    def __init__(self):
        super().__init__()
        initial = _inverse_softplus(0.03)
        self.cold = nn.Parameter(torch.tensor(initial))
        self.hot = nn.Parameter(torch.tensor(initial))
        self.load = nn.Parameter(torch.tensor(initial))
        self.mean_load = nn.Parameter(torch.tensor(initial))
        self.variation = nn.Parameter(torch.tensor(0.0))
        self.cold_load = nn.Parameter(torch.tensor(initial))
        self.hot_load = nn.Parameter(torch.tensor(0.0))

    def coefficients(self):
        softplus = torch.nn.functional.softplus
        # Lower temperature and larger load cannot increase delivered capacity;
        # high temperature may increase short-term availability.  Cutoff is zero
        # in the point bridge because it never varies within a classic-NASA cell.
        return torch.stack([
            -softplus(self.cold), softplus(self.hot),
            -softplus(self.load), -softplus(self.mean_load),
            self.variation, torch.zeros_like(self.cold),
            -softplus(self.cold_load), self.hot_load,
        ])

    def forward(self, design):
        return design @ self.coefficients()


class _BridgeModel(nn.Module):
    def __init__(self, n_features, hidden_size=32, student_df=3.0,
                 initial_rate=0.003):
        super().__init__()
        self.transition = _Transition(n_features, hidden_size, initial_rate)
        self.bridge = _ProtocolBridge()
        self.log_residual_scale = nn.Parameter(torch.tensor(np.log(0.05)))
        self.student_df = float(student_df)

    def forward(self, transition, protocol_design):
        rate, gate = self.transition(transition)
        latent = torch.cumsum(rate, 0)
        effect = self.bridge(protocol_design)
        return latent, effect, gate

    def residual_scale(self):
        return torch.clamp(torch.exp(self.log_residual_scale), 0.005, 0.5)


@dataclass
class BridgePrediction:
    observed_mean: np.ndarray
    observed_lower: np.ndarray
    observed_upper: np.ndarray
    observed_members: np.ndarray
    clean_mean: np.ndarray
    latent_mean: np.ndarray
    latent_members: np.ndarray
    reference_mean: np.ndarray
    reference_members: np.ndarray
    jump_probability: np.ndarray
    anchors: list
    scales: np.ndarray
    baselines: np.ndarray
    contamination_probability: np.ndarray
    contamination_multiplier: float


class BridgeDriftEnsemble:
    """Cell-balanced Bridge-DRIFT with prefix-only target adaptation."""

    def __init__(self, seeds=(81, 82, 83), hidden_size=32, epochs=180,
                 patience=25, learning_rate=2e-3, jump_penalty=2e-3,
                 rate_penalty=2e-4, prior_strength=0.2, student_df=3.0,
                 commissioning_points=5, initial_rate=0.003):
        self.seeds = tuple(seeds)
        self.hidden_size = int(hidden_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.learning_rate = float(learning_rate)
        self.jump_penalty = float(jump_penalty)
        self.rate_penalty = float(rate_penalty)
        self.prior_strength = float(prior_strength)
        self.student_df = float(student_df)
        self.commissioning_points = int(commissioning_points)
        self.initial_rate = float(initial_rate)
        self.models = []

    @staticmethod
    def _arrays(cell, mean, scale):
        transition = torch.as_tensor(
            (np.asarray(cell["X_transition"], float) - mean) / scale,
            dtype=torch.float32,
        )
        design = torch.as_tensor(
            np.asarray(cell.get("bridge_design", bridge_design(
                cell["U_protocol"])), float), dtype=torch.float32,
        )
        capacity = torch.as_tensor(
            np.asarray(cell["capacity"], float), dtype=torch.float32,
        )
        return transition, design, capacity

    def _cell_loss(self, model, cell, mean, scale):
        transition, design, capacity = self._arrays(cell, mean, scale)
        latent, effect, gate = model(transition, design)
        count = min(self.commissioning_points, len(capacity))
        log_capacity = torch.log(torch.clamp(capacity, min=1e-6))
        baseline = torch.median(
            log_capacity[:count] + latent[:count] - effect[:count])
        residual = log_capacity - (baseline - latent + effect)
        sigma = model.residual_scale()
        df = model.student_df
        robust = torch.mean(
            torch.log(sigma) + 0.5 * (df + 1.0) *
            torch.log1p((residual / sigma) ** 2 / df))
        return robust, torch.mean(gate), torch.mean(latent * latent)

    def _loss(self, model, cells, mean, scale):
        values = [self._cell_loss(model, cell, mean, scale) for cell in cells]
        robust = torch.stack([value[0] for value in values]).mean()
        gate = torch.stack([value[1] for value in values]).mean()
        latent = torch.stack([value[2] for value in values]).mean()
        return robust + self.jump_penalty * gate + self.rate_penalty * latent

    def fit(self, source, validation):
        if not source or not validation:
            raise ValueError("source and validation physical cells are required")
        pooled = np.concatenate([
            np.asarray(cell["X_transition"], float) for cell in source])
        self.mean_ = np.median(pooled, axis=0)
        self.scale_ = (np.quantile(pooled, .75, axis=0) -
                       np.quantile(pooled, .25, axis=0))
        self.scale_[self.scale_ < 1e-6] = 1.0
        self.models = []
        self.training_audit_ = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            model = _BridgeModel(
                pooled.shape[1], self.hidden_size, self.student_df,
                self.initial_rate)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.learning_rate)
            best, state, wait = np.inf, None, 0
            for epoch in range(self.epochs):
                model.train()
                objective = self._loss(model, source, self.mean_, self.scale_)
                optimizer.zero_grad()
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                model.eval()
                with torch.no_grad():
                    score = float(self._loss(
                        model, validation, self.mean_, self.scale_))
                if score < best - 1e-7:
                    best, wait = score, 0
                    state = {key: value.detach().clone()
                             for key, value in model.state_dict().items()}
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            if state is None:
                raise RuntimeError("Bridge-DRIFT did not produce a checkpoint")
            model.load_state_dict(state)
            model.eval()
            self.models.append(model)
            self.training_audit_.append({
                "seed": seed,
                "validation_loss": best,
                "epochs_completed": epoch + 1,
                "residual_scale": float(model.residual_scale().detach()),
                **{f"bridge_{index}": float(value) for index, value in
                   enumerate(model.bridge.coefficients().detach())},
            })
        self.fit_contamination(source)
        self.select_contamination(validation)
        self.validation_selected_contamination_ = self.use_contamination_
        # The clean Student-t bridge is the primary robust estimand.  The
        # validation-selected contamination mean is retained as an ablation.
        self.use_contamination_ = False
        self.calibrate(validation)
        return self

    def _raw(self, model, cell, protocol=None):
        transition = torch.as_tensor(
            (np.asarray(cell["X_transition"], float) - self.mean_) /
            self.scale_, dtype=torch.float32)
        protocol = cell["U_protocol"] if protocol is None else protocol
        design = torch.as_tensor(bridge_design(protocol), dtype=torch.float32)
        with torch.no_grad():
            latent, effect, gate = model(transition, design)
        return latent.numpy(), effect.numpy(), gate.numpy()

    def _adapt(self, latent, effect, cell, anchors):
        known = np.asarray(sorted(set([0] + list(anchors))), int)
        log_capacity = np.log(np.maximum(
            np.asarray(cell["capacity"], float)[known], 1e-8))
        candidates = np.r_[0.0, np.geomspace(0.05, 8.0, 96)]
        best = None
        for scale in candidates:
            baseline = float(np.median(
                log_capacity + scale * latent[known] - effect[known]))
            residual = log_capacity - (
                baseline - scale * latent[known] + effect[known])
            absolute = np.abs(residual)
            huber = np.where(absolute <= .08, .5 * residual ** 2,
                             .08 * (absolute - .04)).mean()
            objective = float(huber + self.prior_strength *
                              (np.log(max(scale, .05)) ** 2) /
                              max(len(known), 1))
            if best is None or objective < best[0]:
                best = objective, float(scale), baseline
        return best[1], best[2]

    def predict(self, cell, anchors=None, alpha=0.10, use_contamination=None):
        if not self.models:
            raise RuntimeError("model has not been fitted")
        anchors = (early_prefix_indices(len(cell["capacity"]))
                   if anchors is None else list(anchors))
        if not anchors:
            raise ValueError("at least one prefix capacity anchor is required")
        clean, latent_states, reference, gates, scales, baselines = [], [], [], [], [], []
        reference_u = reference_protocol(len(cell["capacity"]))
        for model in self.models:
            latent, effect, gate = self._raw(model, cell)
            _, reference_effect, _ = self._raw(
                model, cell, protocol=reference_u)
            scale, baseline = self._adapt(latent, effect, cell, anchors)
            state = scale * latent
            clean.append(np.exp(baseline - state + effect))
            reference.append(np.exp(baseline - state + reference_effect))
            latent_states.append(state)
            gates.append(gate)
            scales.append(scale)
            baselines.append(baseline)
        clean = np.asarray(clean)
        reference = np.asarray(reference)
        latent_states = np.asarray(latent_states)
        clean_mean = np.exp(np.log(np.maximum(clean, 1e-8)).mean(0))
        probability = self._contamination_probability(
            cell, clean_mean, anchors)
        multiplier = float(getattr(self, "contamination_multiplier_", 0.10))
        selected = (getattr(self, "use_contamination_", False)
                    if use_contamination is None else bool(use_contamination))
        expected_factor = (1.0 - probability * (1.0 - multiplier)
                           if selected
                           else np.ones_like(probability))
        observed = clean * expected_factor[None]
        log_members = np.log(np.maximum(observed, 1e-8))
        log_mean = log_members.mean(0)
        epistemic = log_members.std(0, ddof=1) if len(observed) > 1 else np.zeros(observed.shape[1])
        residual = float(getattr(self, "calibration_path_radius_", 0.15))
        halfwidth = residual + student_t.ppf(1.0 - alpha / 2.0, self.student_df) * epistemic
        return BridgePrediction(
            observed_mean=np.exp(log_mean),
            observed_lower=np.exp(log_mean - halfwidth),
            observed_upper=np.exp(log_mean + halfwidth),
            observed_members=observed,
            clean_mean=clean_mean,
            latent_mean=latent_states.mean(0),
            latent_members=latent_states,
            reference_mean=reference.mean(0),
            reference_members=reference,
            jump_probability=np.mean(gates, axis=0),
            anchors=anchors,
            scales=np.asarray(scales),
            baselines=np.asarray(baselines),
            contamination_probability=probability,
            contamination_multiplier=multiplier,
        )

    def _clean_center(self, cell, anchors):
        values = []
        for model in self.models:
            latent, effect, _ = self._raw(model, cell)
            scale, baseline = self._adapt(latent, effect, cell, anchors)
            values.append(np.exp(baseline - scale * latent + effect))
        values = np.asarray(values)
        return np.exp(np.log(np.maximum(values, 1e-8)).mean(0))

    def fit_contamination(self, source, threshold=0.55):
        """Fit a cell-balanced low-capacity contamination occurrence model."""
        features, labels, weights, low_ratios = [], [], [], []
        for cell in source:
            all_anchors = list(range(1, len(cell["capacity"])))
            center = self._clean_center(cell, all_anchors)
            ratio = np.asarray(cell["capacity"], float) / np.maximum(center, 1e-8)
            flag = ratio < float(threshold)
            features.append(bridge_design(cell["U_protocol"]))
            labels.append(flag.astype(int))
            weights.append(np.full(len(flag), 1.0 / len(flag)))
            low_ratios.extend(ratio[flag].tolist())
        x = np.concatenate(features)
        y = np.concatenate(labels)
        sample_weight = np.concatenate(weights)
        self.contamination_threshold_ = float(threshold)
        self.contamination_prevalence_ = float(
            np.average(y, weights=sample_weight))
        if len(np.unique(y)) == 2:
            self.contamination_model_ = LogisticRegression(
                C=1.0, max_iter=1000, random_state=17).fit(
                    x, y, sample_weight=sample_weight)
            self.contamination_constant_ = None
        else:
            self.contamination_model_ = None
            self.contamination_constant_ = float(y[0])
        self.contamination_multiplier_ = float(np.clip(
            np.median(low_ratios) if low_ratios else 0.10, 0.02, 0.50))
        return self

    def select_contamination(self, validation):
        """Freeze mixture-vs-clean observation output on validation cells only."""
        self.use_contamination_ = True
        mixture_rmse, clean_rmse = [], []
        for cell in validation:
            prediction = self.predict(cell)
            last = max(prediction.anchors)
            truth = np.asarray(cell["capacity"], float)[last + 1:]
            mixture = prediction.observed_mean[last + 1:]
            clean = prediction.clean_mean[last + 1:]
            mixture_rmse.append(float(np.sqrt(np.mean((mixture - truth) ** 2))))
            clean_rmse.append(float(np.sqrt(np.mean((clean - truth) ** 2))))
        self.validation_mixture_RMSE_ = float(np.mean(mixture_rmse))
        self.validation_clean_RMSE_ = float(np.mean(clean_rmse))
        self.use_contamination_ = bool(
            self.validation_mixture_RMSE_ < self.validation_clean_RMSE_)
        return self

    def _base_contamination_probability(self, protocol):
        design = bridge_design(protocol)
        if getattr(self, "contamination_model_", None) is not None:
            return self.contamination_model_.predict_proba(design)[:, 1]
        return np.full(len(design), getattr(
            self, "contamination_constant_", 0.0), float)

    def _contamination_probability(self, cell, clean_center, anchors):
        base = np.clip(self._base_contamination_probability(
            cell["U_protocol"]), 1e-4, 1.0 - 1e-4)
        known = np.asarray(sorted(set([0] + list(anchors))), int)
        observed_ratio = (np.asarray(cell["capacity"], float)[known] /
                          np.maximum(clean_center[known], 1e-8))
        observed = float(np.sum(
            observed_ratio < self.contamination_threshold_))
        prior_strength = 5.0
        posterior = ((observed + prior_strength * float(np.mean(base[known]))) /
                     (len(known) + prior_strength))
        prior = float(np.clip(np.mean(base[known]), 1e-4, 1.0 - 1e-4))
        posterior = float(np.clip(posterior, 1e-4, 1.0 - 1e-4))
        offset = (np.log(posterior / (1.0 - posterior)) -
                  np.log(prior / (1.0 - prior)))
        logits = np.log(base / (1.0 - base)) + offset
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))

    def calibrate(self, validation, alpha=0.10):
        point_scores, path_scores = [], []
        # Temporarily use a zero radius so prediction supplies only ensemble spread.
        self.calibration_path_radius_ = 0.0
        for cell in validation:
            prediction = self.predict(cell, alpha=alpha)
            last = max(prediction.anchors)
            truth = np.log(np.maximum(
                np.asarray(cell["capacity"], float)[last + 1:], 1e-8))
            center = np.log(np.maximum(
                prediction.observed_mean[last + 1:], 1e-8))
            if len(truth):
                absolute = np.abs(truth - center)
                point_scores.extend(absolute.tolist())
                path_scores.append(float(np.max(absolute)))
        self.calibration_point_scores_ = np.asarray(point_scores)
        self.calibration_path_scores_ = np.asarray(path_scores)
        self.calibration_point_radius_ = (float(np.quantile(
            point_scores, 1.0 - alpha)) if point_scores else 0.15)
        # Cell-level maximum residual protects an entire suffix empirically.  No
        # finite-sample 90% claim is made when validation has fewer than 9 cells.
        self.calibration_path_radius_ = (float(np.quantile(
            path_scores, 1.0 - alpha)) if path_scores else 0.20)
        return self

    def protocol_support_score(self, cell, prefix_only=False):
        protocol = bridge_design(cell["U_protocol"])
        if prefix_only:
            last = max(early_prefix_indices(len(protocol)))
            protocol = protocol[:last + 1]
        center = getattr(self, "protocol_center_", None)
        scale = getattr(self, "protocol_scale_", None)
        if center is None:
            raise RuntimeError("protocol support reference is not fitted")
        z = (protocol - center) / scale
        return float(np.max(np.sqrt(np.mean(z * z, axis=1))))

    def fit_protocol_support(self, source):
        values = np.concatenate([bridge_design(c["U_protocol"]) for c in source])
        self.protocol_center_ = np.median(values, axis=0)
        self.protocol_scale_ = (np.quantile(values, .75, axis=0) -
                                np.quantile(values, .25, axis=0))
        self.protocol_scale_[self.protocol_scale_ < 1e-4] = 1.0
        self.protocol_reference_scores_ = np.asarray([
            self.protocol_support_score(cell, prefix_only=True) for cell in source])
        return self

    def protocol_support_p(self, cell, prefix_only=False):
        score = self.protocol_support_score(cell, prefix_only=prefix_only)
        reference = self.protocol_reference_scores_
        return (1.0 + float(np.sum(reference >= score))) / (len(reference) + 1.0)

    def scenario_envelope(self, cell, protocols, anchors=None, alpha=0.10):
        """Union over user-supplied protocol or protocol/exposure scenarios.

        Each scenario may be a protocol array or a mapping containing
        ``U_protocol`` and, when future aging exposure is also uncertain,
        ``X_transition``.  The union is the identified prediction, not a mixture
        average that assumes an unprovided future policy distribution.
        """
        predictions = []
        for scenario in protocols:
            item = dict(cell)
            if isinstance(scenario, dict):
                item["U_protocol"] = np.asarray(
                    scenario["U_protocol"], np.float32)
                if "X_transition" in scenario:
                    item["X_transition"] = np.asarray(
                        scenario["X_transition"], np.float32)
            else:
                item["U_protocol"] = np.asarray(scenario, np.float32)
            item["bridge_design"] = bridge_design(item["U_protocol"])
            predictions.append(self.predict(item, anchors=anchors, alpha=alpha))
        lower = np.min([prediction.observed_lower for prediction in predictions], axis=0)
        upper = np.max([prediction.observed_upper for prediction in predictions], axis=0)
        return {"lower": lower, "upper": upper, "predictions": predictions}

    def safe_decision(self, cell, prediction=None, alpha=0.10):
        """Prefix-only support decision with distance-inflated path interval."""
        prediction = self.predict(cell, alpha=alpha) if prediction is None else prediction
        score = self.protocol_support_score(cell, prefix_only=True)
        reference = self.protocol_reference_scores_
        threshold = float(np.quantile(reference, .95)) if len(reference) else 1.0
        inflation = max(1.0, score / max(threshold, 1e-8))
        center = np.log(np.maximum(prediction.observed_mean, 1e-8))
        lower = np.log(np.maximum(prediction.observed_lower, 1e-8))
        upper = np.log(np.maximum(prediction.observed_upper, 1e-8))
        halfwidth = np.maximum(center - lower, upper - center) * inflation
        support_p = self.protocol_support_p(cell, prefix_only=True)
        return {
            "prediction": prediction,
            "support_score": score,
            "support_threshold": threshold,
            "support_p": support_p,
            "accepted": support_p > .05,
            "inflation": inflation,
            "lower": np.exp(center - halfwidth),
            "upper": np.exp(center + halfwidth),
        }
