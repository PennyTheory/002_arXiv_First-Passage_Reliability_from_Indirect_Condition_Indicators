import numpy as np

from drift.battery_sequence import _windows


class IdentityScaler:
    def transform(self, values):
        return values


def test_sequence_windows_do_not_cross_physical_cells():
    cells = []
    for offset in (0.0, 100.0):
        values = offset + np.arange(12, dtype=float)[:, None]
        cells.append({
            "X_minimal": values,
            "rate_per_cycle": np.arange(12, dtype=float),
            "W": np.arange(12, dtype=float),
        })
    features, labels, weights = _windows(
        cells, IdentityScaler(), "X_minimal", window=4, label_scale=2.0)
    assert features.shape == (18, 4, 1)
    assert not np.any((features.min(axis=1) < 50.0) &
                      (features.max(axis=1) > 50.0))
    assert np.isclose(weights[:9].sum(), 1.0)
    assert np.isclose(weights[9:].sum(), 1.0)
    assert labels[0] == 1.5
