import numpy as np

from data.battery_nasa_classic_cet import _extract


def _cycle(kind, capacity=None, hour=0):
    data = {"Time": np.array([0., 3600.]), "Current_measured": np.ones(2),
            "Voltage_measured": 3*np.ones(2), "Temperature_measured": 25*np.ones(2)}
    if capacity is not None: data["Capacity"] = capacity
    return {"type": kind, "ambient_temperature": 25.,
            "time": np.array([2020, 1, 1, hour, 0, 0]), "data": data}


def test_current_discharge_is_shifted_to_next_interval():
    cycles = []
    for i in range(12):
        cycles.extend([_cycle("charge", hour=2*i),
                       _cycle("discharge", 2-.01*i, hour=2*i+1)])
    cell = _extract("B0005", cycles, "target")
    assert cell["X_cet"].shape == (12, 30)
    assert cell["X_cet"][0, 0] == 0
    assert cell["X_cet"][1, 0] > 0
    assert cell["current_discharge_used_for_own_label"] is False
