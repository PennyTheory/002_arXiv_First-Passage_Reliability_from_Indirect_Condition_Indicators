import numpy as np

from drift.battery_hierarchical import (
    CellBalancedRateEnsemble, _posterior_scale, early_prefix_indices,
)


def test_posterior_scale_uses_prefix_gaps_only():
    rate = np.ones(20)
    state = 2.0 * np.arange(20, dtype=float)
    anchors = [2, 4, 6]
    scale, _ = _posterior_scale(
        rate, state, anchors, np.ones(20), prior_strength=0.0)
    changed = state.copy()
    changed[7:] = 1000.0
    changed_scale, _ = _posterior_scale(
        rate, changed, anchors, np.ones(20), prior_strength=0.0)
    assert np.isclose(scale, 2.0)
    assert np.isclose(changed_scale, scale)


def test_prefix_indices_exclude_suffix():
    anchors = early_prefix_indices(101, anchors=12, fraction=0.2)
    assert len(anchors) == 12
    assert max(anchors) == 20


def test_cell_balanced_model_produces_monotone_state():
    rng = np.random.default_rng(4)
    cells = []
    for index in range(4):
        x = rng.normal(size=(30, 3))
        state = np.arange(30, dtype=float) * (index + 1) / 10.0
        cells.append({
            "X_minimal": x, "W": state,
            "delta": np.r_[0.0, np.diff(state)],
            "rate_per_cycle": np.r_[0.0, np.diff(state)],
            "cycle_gap": np.ones(30),
        })
    model = CellBalancedRateEnsemble(
        n_members=2, n_estimators=8, min_samples_leaf=2).fit(cells)
    prediction = model.predict(cells[0])
    assert prediction["members"].shape == (2, 30)
    assert np.all(np.diff(prediction["mean"]) >= -1e-12)
    assert max(prediction["anchors"]) < 10
