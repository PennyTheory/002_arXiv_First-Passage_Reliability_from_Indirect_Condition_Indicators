import numpy as np

from data.battery_nasa_pcoe import (
    NASA_CONDITIONS, NASA_TARGETS, _extract_cell,
)


def _step(comment, current, duration=60.0, kind="D", offset=0.0):
    time = np.linspace(0.0, duration, 24)
    current_values = np.full(24, current, float)
    return {
        "comment": comment, "type": kind, "relativeTime": time,
        "time": time + offset, "current": current_values,
        "voltage": 4.0 - 0.01 * time + 0.001 * offset,
        "temperature": np.full(24, 25.0 + 0.001 * offset),
    }


def _synthetic_steps(reference_scale=1.0):
    steps = []
    exposure = 0
    for diagnostic, duration in enumerate((7200, 6900, 6500, 6100, 5700, 5300)):
        for _ in range(3):
            exposure += 1
            steps.append(_step(
                "discharge (random walk)", 1.0 + 0.1 * diagnostic,
                offset=100.0 * exposure))
        steps.append(_step(
            "reference discharge", reference_scale,
            duration=duration, offset=1000.0 * diagnostic))
        if diagnostic == 0:
            steps.append(_step(
                "reference discharge", reference_scale,
                duration=duration - 36, offset=1000.0 * diagnostic + 10))
        if diagnostic == 2:
            steps.append(_step(
                "reference discharge", 0.0, duration=300,
                kind="R", offset=1000.0 * diagnostic + 10))
    return steps


def test_locked_cell_inventory_and_conditions():
    assert NASA_TARGETS == tuple(f"RW{i}" for i in range(1, 29))
    assert len(NASA_CONDITIONS) == 28
    assert len(set(NASA_CONDITIONS.values())) == 7


def test_reference_labels_never_enter_operational_features():
    reference = _extract_cell(_synthetic_steps(1.0), "RWX", "synthetic")
    changed = _extract_cell(_synthetic_steps(0.8), "RWX", "synthetic")
    assert np.allclose(reference["X_minimal"], changed["X_minimal"])
    assert not np.allclose(reference["capacity"], changed["capacity"])
    assert np.all(reference["feature_last_step_position"] <
                  reference["label_first_step_position"])


def test_replicates_bad_records_and_physical_gaps_are_deterministic():
    cell = _extract_cell(_synthetic_steps(), "RWX", "synthetic")
    assert len(cell["W"]) == 6
    assert cell["technical_replicates_collapsed"] == 1
    assert cell["invalid_reference_records"] == 1
    assert np.array_equal(cell["cycle_index"], np.arange(3, 19, 3))
    assert np.array_equal(cell["cycle_gap"], np.r_[1.0, np.full(5, 3.0)])
    assert np.all(np.diff(cell["W"]) >= 0)
    assert cell["X_minimal"].shape == (6, 216)


def test_one_bad_operational_segment_does_not_remove_a_diagnostic():
    steps = _synthetic_steps()
    bad = _step("discharge (random walk)", 1.0)
    for key in ("current", "voltage", "temperature"):
        bad[key] = bad[key][:1]
    first_reference = next(
        index for index, step in enumerate(steps)
        if step["comment"] == "reference discharge")
    steps.insert(first_reference, bad)
    cell = _extract_cell(steps, "RWX", "synthetic")
    assert len(cell["W"]) == 6
    assert cell["feature_last_step_position"][0] < cell["label_first_step_position"][0]
