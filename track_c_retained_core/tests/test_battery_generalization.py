import numpy as np

from data.battery_generalization import (
    DIAGNOSTIC_POINTS, _eol_boundary_metadata, charge_diagnostic_features,
)


def test_charge_diagnostics_use_fixed_current_cycle_support():
    time = np.linspace(0.0, 20.0, 100)
    current = np.r_[np.full(70, 2.0), np.full(30, -2.0)]
    voltage = 3.0 + 0.6 * time / time.max()
    charge_capacity = np.minimum(time / 20.0, 0.7)
    temperature = 25.0 + 0.1 * time
    features = charge_diagnostic_features(
        current, voltage, time, charge_capacity, temperature)
    assert features.shape == (3 * DIAGNOSTIC_POINTS + 6,)
    assert np.all(np.isfinite(features))
    assert features[-5] > 0.0


def test_discharge_segment_does_not_change_charge_diagnostics():
    time = np.linspace(0.0, 20.0, 100)
    current = np.r_[np.full(60, 1.0), np.full(40, -1.0)]
    voltage = np.linspace(3.0, 3.6, 100)
    capacity = np.linspace(0.0, 1.0, 100)
    reference = charge_diagnostic_features(current, voltage, time, capacity)
    voltage[60:] = 100.0
    capacity[60:] = 100.0
    changed = charge_diagnostic_features(current, voltage, time, capacity)
    assert np.allclose(reference, changed)


def test_eol_boundary_metadata_excludes_boundary_and_later_records():
    stop, excluded = _eol_boundary_metadata(326, 300)
    assert stop == 299
    assert excluded == 27
