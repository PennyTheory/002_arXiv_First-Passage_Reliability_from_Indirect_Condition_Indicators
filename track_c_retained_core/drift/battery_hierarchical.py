"""Cell-balanced monotone state models for battery-domain diagnostics."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def early_prefix_indices(n, anchors=12, fraction=0.20):
    if n < 2:
        return []
    end = int(np.clip(round(float(fraction) * (n - 1)), 1, n - 1))
    return sorted(set(np.rint(np.linspace(1, end, min(int(anchors), end)))
                      .astype(int).tolist()))


def source_state_factor(cells, reference_span=100.0):
    spans = np.asarray([np.ptp(np.asarray(cell["W"], float)) for cell in cells])
    spans = spans[np.isfinite(spans) & (spans > 0)]
    if not len(spans):
        raise ValueError("No positive source state spans")
    return float(reference_span / np.median(spans))


def scale_cells(cells, factor):
    scaled = []
    for cell in cells:
        item = dict(cell)
        item["W"] = np.asarray(cell["W"], float) * float(factor)
        item["delta"] = np.r_[0.0, np.diff(item["W"])]
        gaps = np.asarray(item.get("cycle_gap", np.ones(len(item["W"]))), float)
        gaps = np.maximum(gaps, 1.0)
        item["rate_per_cycle"] = item["delta"] / gaps
        scaled.append(item)
    return scaled


def _posterior_scale(rate, state, anchors, gaps, prior_mean=1.0,
                     prior_strength=0.25, lower=0.05, upper=10.0):
    """Gaussian empirical-Bayes update for a positive cell random scale."""
    known = [0] + sorted(int(index) for index in anchors)
    predicted, observed = [], []
    for left, right in zip(known[:-1], known[1:]):
        predicted.append(float(np.sum(rate[left + 1:right + 1] *
                                      gaps[left + 1:right + 1])))
        observed.append(float(state[right] - state[left]))
    predicted = np.asarray(predicted)
    observed = np.asarray(observed)
    information = float(predicted @ predicted)
    numerator = float(predicted @ observed)
    strength = float(prior_strength) * max(information, 1e-8)
    scale = (numerator + strength * float(prior_mean)) / (information + strength)
    return float(np.clip(scale, lower, upper)), {
        "scale_information": information,
        "scale_prior_strength": strength,
        "raw_scale": numerator / information if information > 1e-12 else np.nan,
    }


class CellBalancedRateEnsemble:
    """Hierarchical bootstrap approximation for a positive rate process.

    Physical cells, rather than individual cycles, receive equal training mass.
    Cell bootstraps represent between-cell uncertainty; tree randomness captures
    conditional model uncertainty.  A target-cell random scale is updated from
    early prefix anchors only, and the state is integrated monotonically.
    """

    def __init__(self, n_members=10, n_estimators=160, min_samples_leaf=8,
                 max_features=0.7, seed=61, prior_strength=0.25):
        self.n_members = int(n_members)
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = float(max_features)
        self.seed = int(seed)
        self.prior_strength = float(prior_strength)
        self.models = []

    def fit(self, cells, feature_key="X_minimal"):
        if not cells:
            raise ValueError("At least one physical cell is required")
        self.feature_key = feature_key
        rng = np.random.default_rng(self.seed)
        self.models = []
        for member in range(self.n_members):
            chosen = rng.integers(0, len(cells), size=len(cells))
            selected = [cells[index] for index in chosen]
            features = np.concatenate([
                np.asarray(cell[feature_key], float) for cell in selected])
            labels = np.concatenate([
                np.asarray(cell["rate_per_cycle"], float) for cell in selected])
            weights = np.concatenate([
                np.full(len(cell["W"]), 1.0 / len(cell["W"]))
                for cell in selected])
            model = ExtraTreesRegressor(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self.seed + member,
                n_jobs=-1,
            ).fit(features, labels, sample_weight=weights)
            self.models.append(model)
        return self

    def predict(self, cell, anchors=None):
        if not self.models:
            raise RuntimeError("Model has not been fitted")
        anchors = early_prefix_indices(len(cell["W"])) if anchors is None else anchors
        if not anchors:
            raise ValueError("At least one prefix anchor is required")
        features = np.asarray(cell[self.feature_key], float)
        gaps = np.maximum(np.asarray(
            cell.get("cycle_gap", np.ones(len(cell["W"]))), float), 1.0)
        member_states, scales, scale_info = [], [], []
        last = int(max(anchors))
        for model in self.models:
            rate = np.maximum(model.predict(features), 0.0)
            scale, info = _posterior_scale(
                rate, np.asarray(cell["W"], float), anchors, gaps,
                prior_strength=self.prior_strength)
            rate *= scale
            state = np.empty(len(rate), float)
            state[:last + 1] = np.asarray(cell["W"], float)[:last + 1]
            state[last + 1:] = state[last] + np.cumsum(
                rate[last + 1:] * gaps[last + 1:])
            state = np.maximum.accumulate(state)
            member_states.append(state)
            scales.append(scale)
            scale_info.append(info)
        member_states = np.asarray(member_states)
        return {
            "mean": member_states.mean(axis=0),
            "variance": member_states.var(axis=0, ddof=1)
            if len(member_states) > 1 else np.zeros(member_states.shape[1]),
            "members": member_states,
            "scales": np.asarray(scales),
            "scale_information": scale_info,
            "anchors": anchors,
        }


def charge_throughput_control(cell, factor=1.0):
    """Current-cycle coulomb-counting control, not a learned predictor.

    The throughput summary is the fifth feature from the end in the v2 cache.
    It is deliberately exposed as an identifiability/label-proxy control and
    must not be described as a forecasting model.
    """
    throughput = np.asarray(cell["X"], float)[:, -5]
    proxy = np.maximum.accumulate(throughput[0] - throughput) * float(factor)
    anchors = early_prefix_indices(len(proxy))
    last = max(anchors)
    state = np.asarray(cell["W"], float)
    estimate = state[last] + proxy - proxy[last]
    estimate[:last + 1] = state[:last + 1]
    return np.maximum.accumulate(estimate), anchors
