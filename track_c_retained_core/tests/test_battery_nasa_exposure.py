import numpy as np

from data.battery_nasa_exposure import _phase, _step_statistics


def test_operational_phase_classification_excludes_reference_records():
    assert _phase("discharge (random walk)") == 0
    assert _phase("charge (random walk)") == 1
    assert _phase("rest (random walk)") == 2
    assert _phase("reference charge") is None


def test_step_statistics_integrates_physical_charge_and_energy():
    step = {
        "relativeTime": np.array([0.0, 3600.0]),
        "current": np.array([2.0, 2.0]),
        "voltage": np.array([3.0, 3.0]),
        "temperature": np.array([25.0, 25.0]),
    }
    values = _step_statistics(step)
    assert np.allclose(values[:4], [2.0, 6.0, 1.0, 1.0])
