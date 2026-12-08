import numpy as np
import torch

from drift.adaptive_trajectory_calibration import (
    BiasDifficultyShapeModel, CalibrationRecord, RateAdaptationPrior,
    adapt_prefix_dynamics, select_width_threshold, strict_cvplus_band,
    trajectory_nonconformity,
)
from drift.joint_observation_state import ObservationUnit


class _DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("bridge_quadratic_raw", torch.tensor(0.2))
        self.protocol_nonreference = torch.nn.Parameter(torch.zeros(3))

    @property
    def bridge_quadratic(self):
        return self.bridge_quadratic_raw

    def latent(self, controls):
        time = controls[..., 0]
        return time - time[..., :1]


def _unit(observations):
    n = len(observations)
    time = np.linspace(0.0, 1.0, n)
    return ObservationUnit(
        name="dummy", role="target",
        controls=np.column_stack([time, np.zeros((n, 4))]).astype(np.float32),
        protocols=np.zeros(n, np.int64), observations=np.asarray(observations, np.float32),
        true_latent=np.zeros(n, np.float32), true_sensitivity=1.0,
        true_intercept=2.0, knee_time=None)


def test_prefix_rate_adaptation_cannot_see_suffix_mutation():
    model = _DummyModel()
    base = 2.0 - np.linspace(0.0, 1.0, 30)
    first = _unit(np.r_[base[:10], np.zeros(20)])
    second = _unit(np.r_[base[:10], np.full(20, 999.0)])
    arguments = dict(
        prefix_length=10, prior=RateAdaptationPrior(), mode="scale_warp",
        prior_strength=1.0, device="cpu")
    prediction_a = adapt_prefix_dynamics(model, first, **arguments)
    prediction_b = adapt_prefix_dynamics(model, second, **arguments)
    assert np.allclose(prediction_a.observation, prediction_b.observation)
    assert prediction_a.log_rate_scale == prediction_b.log_rate_scale
    assert prediction_a.rate_warp == prediction_b.rate_warp


def _record(index, late_multiplier=1.0):
    n = 20
    horizon = np.linspace(0.0, 1.0, n)
    center = np.zeros(n)
    truth = (0.01 * index + 0.02 * horizon
             + late_multiplier * 0.08 * horizon**2)
    features = np.array([index, index**2, 1.0], float)
    return CalibrationRecord(
        name=f"u{index}", fold=index % 2, features=features,
        truth=truth, center=center, lower=center, upper=center,
        scenario_lower=center, scenario_upper=center,
        prefix_scale=1.0, suffix_start=5)


def test_meta_shape_is_positive_and_allocates_no_less_width_late():
    records = [_record(index, 1.0 + 0.1 * index) for index in range(6)]
    model = BiasDifficultyShapeModel().fit(records)
    prediction = model.predict(records[0].features, 15)
    assert np.all(prediction.scale > 0)
    assert prediction.scale[-1] >= prediction.scale[0]
    assert np.isfinite(prediction.bias).all()


def test_nonconformity_is_zero_inside_band_and_scaled_outside():
    assert trajectory_nonconformity([0.0, 1.0], [-1.0, 0.0], [1.0, 2.0], [1, 1]) == 0
    assert np.isclose(
        trajectory_nonconformity([0.0, 3.0], [-1.0, 0.0], [1.0, 2.0], [1, 0.5]),
        2.0)


def test_cvplus_uses_finite_sample_tail_order_statistics():
    lower = np.arange(19)[:, None] + np.zeros((19, 3))
    upper = lower + 10.0
    band = strict_cvplus_band(
        lower, upper, structural_lower=lower, structural_upper=upper,
        scenario_lower=lower, scenario_upper=upper,
        calibration_scores=np.arange(19), alpha=0.10)
    assert band.tail_rank == 1
    assert np.allclose(band.lower, 0.0)
    assert np.allclose(band.upper, 28.0)


def test_width_threshold_is_selected_without_target_inputs():
    threshold, frontier = select_width_threshold(
        [0.2, 0.3, 0.4, 1.5], [True, True, True, False],
        minimum_coverage=0.9, minimum_acceptance=0.5)
    assert threshold == 0.3
    assert frontier[-1]["acceptance"] == 1.0
