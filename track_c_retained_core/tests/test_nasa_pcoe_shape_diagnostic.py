import numpy as np

from experiments.run_nasa_pcoe_postunlock_shape_diagnostic import _shape_only


def test_shape_only_removes_raw_curve_and_summary_coordinates():
    values = np.arange(2 * 216, dtype=float).reshape(2, 216)
    cell = _shape_only({"cond": "x", "X_minimal": values})
    assert cell["X_shape"].shape == (2, 96)
    assert np.array_equal(cell["X_shape"][0, :16], np.arange(16, 32))
    assert np.array_equal(cell["X_shape"][0, 16:32], np.arange(52, 68))
