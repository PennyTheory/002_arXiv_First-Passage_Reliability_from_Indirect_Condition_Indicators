import numpy as np

from data.battery_bridge import bridge_design
from drift.bridge_drift import BridgeDriftEnsemble


def _cell(name, cold=False):
    n = 16
    transition = np.column_stack([
        np.linspace(0, 1, n), np.ones(n), np.zeros((n, 2)),
    ]).astype(np.float32)
    temperature = np.full(n, 5.0 if cold else 25.0)
    temperature[8:] = 25.0
    protocol = np.column_stack([
        temperature, np.ones(n), np.ones(n), np.zeros(n),
        np.full(n, 2.7), np.ones(n),
    ]).astype(np.float32)
    latent = np.linspace(0, .20, n)
    reversible = np.where(temperature < 10, -.25, 0.0)
    capacity = 2.0 * np.exp(-latent + reversible)
    return {
        "cond": name, "X_transition": transition,
        "U_protocol": protocol, "bridge_design": bridge_design(protocol),
        "capacity": capacity, "cycle_index": np.arange(n),
    }


def test_bridge_prediction_is_suffix_blind_and_latent_monotone():
    source = [_cell("s1", True), _cell("s2")]
    validation = [_cell("v", True)]
    model = BridgeDriftEnsemble(
        seeds=(1,), hidden_size=8, epochs=5, patience=2).fit(
            source, validation).fit_protocol_support(source)
    target = _cell("t", True)
    result = model.predict(target)
    changed = dict(target)
    changed["capacity"] = target["capacity"].copy()
    changed["capacity"][max(result.anchors) + 1:] = 1000.0
    changed_result = model.predict(changed)
    last = max(result.anchors)
    assert np.all(np.diff(result.latent_mean) >= -1e-8)
    assert np.allclose(result.observed_mean[last + 1:],
                       changed_result.observed_mean[last + 1:])
    # Observed capacity may recover when a reversible cold protocol ends.
    assert result.observed_mean[8] > result.observed_mean[7]


def test_scenario_union_contains_each_protocol_prediction():
    source = [_cell("s1", True), _cell("s2")]
    validation = [_cell("v")]
    model = BridgeDriftEnsemble(
        seeds=(2,), hidden_size=8, epochs=4, patience=2).fit(
            source, validation)
    target = _cell("t")
    warm = target["U_protocol"].copy()
    cold = warm.copy(); cold[:, 0] = 5.0
    envelope = model.scenario_envelope(target, [warm, cold])
    for prediction in envelope["predictions"]:
        assert np.all(envelope["lower"] <= prediction.observed_lower + 1e-12)
        assert np.all(envelope["upper"] >= prediction.observed_upper - 1e-12)
    exposure = target["X_transition"].copy(); exposure[:, 0] *= 2
    joint = model.scenario_envelope(target, [
        {"U_protocol": warm, "X_transition": target["X_transition"]},
        {"U_protocol": cold, "X_transition": exposure},
    ])
    assert len(joint["predictions"]) == 2
