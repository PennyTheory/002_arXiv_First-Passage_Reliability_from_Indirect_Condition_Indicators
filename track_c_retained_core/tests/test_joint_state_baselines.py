import numpy as np
import torch

from drift.joint_observation_state import ObservationUnit
from drift.joint_state_baselines import (
    NonlinearStateSpaceVAE, forced_recent_slope, predict_vae_unit,
)


def _unit():
    controls = np.column_stack([
        np.zeros((20, 3)), np.linspace(0, 1, 20), np.zeros(20)])
    observations = 2.0 - 0.02 * np.arange(20)
    return ObservationUnit(
        "u", "target", controls.astype(np.float32),
        (np.arange(20) % 4).astype(np.int64), observations.astype(np.float32),
        np.linspace(0, 1, 20).astype(np.float32), 0.8, 2.0, None)


def test_vae_prefix_prediction_is_monotone_and_finite():
    unit = _unit()
    model = NonlinearStateSpaceVAE(
        2, np.zeros(5), np.ones(5), anchored_scale=True,
        reference_sensitivity=0.8)
    prediction = predict_vae_unit(model, unit, prefix_length=8)
    assert np.all(np.diff(prediction.latent) >= 0)
    assert np.isfinite(prediction.observation).all()


def test_forced_recent_slope_uses_only_prefix_values():
    unit = _unit()
    changed = ObservationUnit(
        unit.name, unit.role, unit.controls, unit.protocols,
        np.r_[unit.observations[:8], np.full(12, 999.0)], unit.true_latent,
        unit.true_sensitivity, unit.true_intercept, unit.knee_time)
    first = forced_recent_slope(unit, prefix_length=8)
    second = forced_recent_slope(changed, prefix_length=8)
    assert np.allclose(first.observation, second.observation)
