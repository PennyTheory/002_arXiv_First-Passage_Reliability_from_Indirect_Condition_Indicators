import numpy as np

from drift.cet_drift import CETDriftEnsemble


def _cell(name, multiplier=1.0):
    x = np.column_stack([np.linspace(0, 1, 12), np.ones(12)])
    delta = multiplier * (0.05 + 0.1 * x[:, 0])
    return {"cond": name, "X_cet": x, "delta_percent": delta,
            "W": np.cumsum(delta)}


def test_cet_prediction_is_monotone_and_suffix_blind():
    source = [_cell("s1"), _cell("s2", 1.1)]
    validation = [_cell("v", .9)]
    model = CETDriftEnsemble(seeds=(1,), epochs=4, patience=2,
                             hidden_size=8).fit(source, validation)
    target = _cell("t")
    result = model.predict(target)
    changed = _cell("t"); changed["W"][max(result.anchors) + 1:] = 10_000
    result_changed = model.predict(changed)
    last = max(result.anchors)
    assert np.all(np.diff(result.mean) >= 0)
    assert np.allclose(result.mean[last + 1:], result_changed.mean[last + 1:])
