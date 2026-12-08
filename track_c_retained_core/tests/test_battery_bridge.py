import numpy as np

from data.battery_bridge import (
    _extract_bridge, bridge_design, joint_protocol_key, protocol_features,
    reference_protocol, support_audit, transport_protocol_key,
)


def _cycle(kind, capacity=None, hour=0, ambient=25.0, current=2.0):
    time = np.arange(0.0, 121.0)
    data = {
        "Time": time,
        "Current_measured": np.full(len(time), current),
        "Voltage_measured": np.full(len(time), 3.5),
        "Temperature_measured": np.full(len(time), ambient),
    }
    if capacity is not None:
        data["Capacity"] = capacity
    return {
        "type": kind,
        "ambient_temperature": ambient,
        "time": np.array([2020, 1, 1, hour, 0, 0]),
        "data": data,
    }


def test_protocol_uses_fixed_current_prefix_not_capacity_or_duration():
    a = _cycle("discharge", 2.0, current=1.0)
    b = _cycle("discharge", 0.1, current=1.0)
    b["data"]["Time"] = np.arange(0.0, 41.0)
    b["data"]["Current_measured"] = np.ones(41)
    assert np.allclose(protocol_features(a, "B0045"),
                       protocol_features(b, "B0045"))


def test_bridge_loader_keeps_raw_capacity_and_shifts_exposure():
    cycles = []
    for i, capacity in enumerate((2.0, 1.9, 1.95, 1.8, 1.7, 1.6)):
        cycles.extend([
            _cycle("charge", hour=2 * i),
            _cycle("discharge", capacity, hour=2 * i + 1),
        ])
    cell = _extract_bridge("B0005", cycles)
    assert np.allclose(cell["capacity"], (2.0, 1.9, 1.95, 1.8, 1.7, 1.6))
    assert cell["X_transition"].shape == (6, 33)
    assert cell["X_transition"][0, 0] == 0
    assert cell["X_transition"][1, 0] > 0
    assert cell["capacity_trace_used"] is False
    assert cell["discharge_duration_used"] is False


def test_reference_bridge_design_and_support_audit():
    assert bridge_design(reference_protocol())[0, 0] == 0
    assert bridge_design(reference_protocol())[0, 1] == 0
    cells = [
        {"cond": "a", "capacity": np.ones(3),
         "U_protocol": np.array([[25, 1, 1, 0, 2.7, 1],
                                  [5, 1, 1, 0, 2.7, 1],
                                  [25, 1, 1, 0, 2.7, 1]])},
        {"cond": "b", "capacity": np.ones(2),
         "U_protocol": np.array([[5, 1, 1, 0, 2.7, 1],
                                  [25, 1, 1, 0, 2.7, 1]])},
    ]
    audit = support_audit(cells)
    assert audit.within_cell_rank >= 1
    assert audit.protocol_components == 1


def test_transport_support_separates_fixed_cutoff_from_reference_state():
    low_cutoff = np.array([25, 1, 1, 0, 2.0, 1])
    high_cutoff = np.array([25, 1, 1, 0, 2.7, 1])
    assert transport_protocol_key(low_cutoff) == transport_protocol_key(high_cutoff)
    assert joint_protocol_key(low_cutoff) != joint_protocol_key(high_cutoff)
