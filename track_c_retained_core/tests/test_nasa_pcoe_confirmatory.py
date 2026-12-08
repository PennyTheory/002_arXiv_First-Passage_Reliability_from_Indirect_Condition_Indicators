import numpy as np

from experiments.run_nasa_pcoe_prospective_confirmatory import (
    _percentage_cell, _recent_positive_rate,
)


def test_percentage_state_uses_first_capacity_not_endpoint():
    cell = {
        "cond": "x", "capacity": np.array([2.0, 1.8, 1.0]),
        "W": np.array([0.0, 0.2, 1.0]),
        "cycle_gap": np.array([1.0, 2.0, 4.0]),
    }
    scaled = _percentage_cell(cell)
    changed = dict(cell, capacity=np.array([2.0, 1.8, 0.1]))
    changed_scaled = _percentage_cell(changed)
    assert np.allclose(scaled["W"], [0.0, 10.0, 50.0])
    assert np.allclose(changed_scaled["W"], scaled["W"])


def test_recent_rate_uses_physical_cycle_gaps():
    cell = {
        "W": np.array([0.0, 1.0, 4.0, 9.0]),
        "cycle_index": np.array([10, 20, 50, 100]),
    }
    estimate = _recent_positive_rate(cell, anchors=[1, 2])
    assert np.allclose(estimate, [0.0, 1.0, 4.0, 9.0])
