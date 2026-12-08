import numpy as np

from drift.joint_observation_state import (
    JointStateBridge,
    _robust_affine_adaptation,
    align_positive_scale,
    latent_metrics,
)


def test_robust_affine_adaptation_recovers_positive_loading():
    state = np.linspace(0, 1, 30)
    observation = 2.1 - 0.8 * state
    observation[5] -= 1.0
    intercept, sensitivity = _robust_affine_adaptation(state, observation)
    assert abs(intercept - 2.1) < 0.03
    assert abs(sensitivity - 0.8) < 0.05


def test_positive_scale_alignment_and_latent_metrics():
    truth = np.linspace(0, 1, 20)
    aligned, scale = align_positive_scale(truth * 3.0, truth)
    assert np.allclose(aligned, truth)
    assert np.isclose(scale, 1 / 3)
    metrics = latent_metrics(truth * 3.0, truth, align_scale=True)
    assert metrics["latent_RMSE"] < 1e-10
    assert metrics["increment_correlation"] > 0.999


def test_model_latent_is_monotone_and_protocol_zero_is_reference():
    model = JointStateBridge(
        2, np.zeros(5), np.ones(5), quadratic_bridge=True,
        anchored_scale=True, reference_sensitivity=0.7)
    controls = np.zeros((2, 12, 5), np.float32)
    import torch
    latent = model.latent(torch.as_tensor(controls)).detach().numpy()
    assert np.all(np.diff(latent, axis=1) >= 0)
    effects = model.protocol_effect(torch.tensor([0, 1, 2, 3])).detach().numpy()
    assert effects[0] == 0.0


def test_independent_curvature_anchor_fixes_bridge_without_latent_labels():
    model = JointStateBridge(
        2, np.zeros(5), np.ones(5), quadratic_bridge=True,
        anchored_scale=True, reference_sensitivity=0.8,
        fixed_bridge_quadratic=0.35)
    assert np.isclose(float(model.bridge_quadratic), 0.35)
    assert "bridge_quadratic_raw" not in dict(model.named_parameters())


def test_distributed_sensitivity_anchors_cover_training_units():
    fixed = [0.7, 0.9]
    model = JointStateBridge(
        2, np.zeros(5), np.ones(5), quadratic_bridge=True,
        anchored_scale=True, reference_sensitivity=0.7,
        fixed_sensitivities=fixed)
    assert np.allclose(model.sensitivities().detach().numpy(), fixed)
