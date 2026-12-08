"""Post-unlock causal inputs for observation--degradation disentanglement.

This module intentionally does not modify the hash-frozen CET loader.  The
prediction origin is 20 seconds after a diagnostic discharge starts: ambient
temperature, declared cutoff, and a fixed-duration current prefix are available,
but discharge duration, capacity, future voltage, and the remaining trace are not.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.io import loadmat

from data.battery_nasa_classic_cet import (
    ALL_CELLS, _datetime, _operation_step, _paths, _rest_statistics,
    experiment_group,
)
from data.battery_nasa_exposure import _step_statistics


PROTOCOL_LOOKAHEAD_SECONDS = 20.0

_CUTOFF = {
    5: 2.7, 6: 2.5, 7: 2.2, 18: 2.5,
    25: 2.0, 26: 2.2, 27: 2.5, 28: 2.7,
    29: 2.0, 30: 2.2, 31: 2.5, 32: 2.7,
    33: 2.0, 34: 2.2, 36: 2.7,
    38: 2.2, 39: 2.5, 40: 2.7,
}
for _index in range(41, 57):
    _CUTOFF[_index] = (2.0, 2.2, 2.5, 2.7)[(_index - 41) % 4]


def declared_cutoff(name):
    """Return the cell-specific lower cutoff documented in NASA README files."""
    return float(_CUTOFF[int(name[1:])])


def _nominal_load(name):
    index = int(name[1:])
    if index in (5, 6, 7, 18):
        return 2.0, 2.0, 0.0
    if 25 <= index <= 28:
        return 2.0, np.sqrt(8.0), 1.0
    if 29 <= index <= 34:
        return 4.0, 4.0, 0.0
    if index == 36:
        return 2.0, 2.0, 0.0
    if 45 <= index <= 48:
        return 1.0, 1.0, 0.0
    if 49 <= index <= 56:
        return 2.0, 2.0, 0.0
    # The mixed-load cohorts require the fixed-duration measured prefix.
    return 2.0, 2.0, 0.0


def _fixed_current_prefix(cycle, name, seconds=PROTOCOL_LOOKAHEAD_SECONDS):
    data = cycle["data"]
    time = np.asarray(data.get("Time", []), float).reshape(-1)
    current = np.asarray(data.get("Current_measured", []), float).reshape(-1)
    length = min(len(time), len(current))
    time, current = time[:length], current[:length]
    finite = np.isfinite(time) & np.isfinite(current)
    time, current = time[finite], np.abs(current[finite])
    fallback = _nominal_load(name)
    if len(time) < 2:
        return (*fallback, 0.0)
    order = np.argsort(time, kind="stable")
    time, current = time[order], current[order]
    time = time - time[0]
    if time[-1] + 1e-9 < seconds:
        return (*fallback, 0.0)
    grid = np.linspace(0.0, seconds, 21)
    values = np.interp(grid, time, current)
    mean = float(np.mean(values)); rms = float(np.sqrt(np.mean(values * values)))
    variation = float(np.std(values) / max(rms, 1e-8))
    return mean, rms, variation, 1.0


def protocol_features(cycle, name):
    """Features known at the 20-second prediction origin.

    Columns are ambient C, absolute current mean/RMS, current coefficient of
    variation, declared cutoff V, and a current-prefix availability mask.
    """
    ambient = float(np.asarray(
        cycle.get("ambient_temperature", 25.0), float).reshape(-1)[0])
    mean, rms, variation, available = _fixed_current_prefix(cycle, name)
    return np.asarray([
        ambient, mean, rms, variation, declared_cutoff(name), available,
    ], dtype=np.float32)


def bridge_design(protocol):
    """Physics-oriented observation-bridge design with a 25 C/1 A reference."""
    protocol = np.asarray(protocol, float)
    temperature = protocol[..., 0]
    mean_current = np.maximum(protocol[..., 1], 0.0)
    rms_current = np.maximum(protocol[..., 2], 0.0)
    variation = np.maximum(protocol[..., 3], 0.0)
    cutoff = protocol[..., 4]
    cold = np.maximum(25.0 - temperature, 0.0) / 20.0
    hot = np.maximum(temperature - 25.0, 0.0) / 20.0
    load = np.log1p(rms_current) / np.log(5.0)
    mean_load = np.log1p(mean_current) / np.log(5.0)
    cutoff_margin = (2.7 - cutoff) / 0.7
    return np.stack([
        cold, hot, load, mean_load, variation, cutoff_margin,
        cold * load, hot * load,
    ], axis=-1).astype(np.float32)


def reference_protocol(n=1):
    row = np.asarray([25.0, 1.0, 1.0, 0.0, 2.7, 1.0], np.float32)
    return np.repeat(row[None], int(n), axis=0)


def _impedance_values(cycle):
    data = cycle.get("data", {})
    values = []
    for key in ("Re", "Rct"):
        array = np.asarray(data.get(key, np.nan))
        if np.iscomplexobj(array):
            array = np.abs(array)
        array = np.asarray(array, float).reshape(-1)
        array = array[np.isfinite(array) & (array >= 0)]
        values.append(float(np.median(array)) if len(array) else 0.0)
    return np.asarray(values, float)


def _extract_bridge(name, cycles):
    from datetime import timedelta

    totals = np.zeros((3, 8), float)
    counts = np.zeros(3, float)
    last_impedance = np.zeros(2, float)
    impedance_available = 0.0
    features, protocols, capacities, cycle_index = [], [], [], []
    previous_start = None
    previous_duration = 0.0
    label_number = 0
    for cycle in cycles:
        start = _datetime(cycle.get("time", []))
        ambient = float(np.asarray(
            cycle.get("ambient_temperature", 25.0), float).reshape(-1)[0])
        if start is not None and previous_start is not None:
            gap = (start - (previous_start + timedelta(
                hours=previous_duration))).total_seconds() / 3600.0
            if 0 < gap < 24 * 30:
                totals[2] += _rest_statistics(gap, ambient)
                counts[2] += 1.0
        kind = str(cycle.get("type", ""))
        duration = 0.0
        if kind in ("charge", "discharge"):
            step = _operation_step(cycle)
            time = np.asarray(step["relativeTime"], float).reshape(-1)
            if len(time) >= 2 and np.all(np.isfinite(time[[0, -1]])):
                duration = max(float(time[-1] - time[0]), 0.0) / 3600.0
        if kind == "charge":
            try:
                totals[1] += _step_statistics(step)
                counts[1] += 1.0
            except ValueError:
                pass
        elif kind == "impedance":
            candidate = _impedance_values(cycle)
            if np.any(candidate > 0):
                last_impedance = candidate
                impedance_available = 1.0
        elif kind == "discharge":
            capacity = np.asarray(
                cycle["data"].get("Capacity", np.nan), float).reshape(-1)
            if len(capacity) and np.isfinite(capacity[0]) and capacity[0] > 0:
                base = np.r_[totals.reshape(-1), counts]
                eis = np.r_[np.log1p(np.maximum(last_impedance, 0.0)),
                            impedance_available]
                masks = (base[-3:] > 0).astype(float)
                features.append(np.r_[np.log1p(np.maximum(base, 0.0)), masks, eis])
                protocols.append(protocol_features(cycle, name))
                capacities.append(float(capacity[0]))
                cycle_index.append(label_number)
                label_number += 1
                totals.fill(0.0)
                counts.fill(0.0)
                try:
                    totals[0] += _step_statistics(step)
                    counts[0] += 1.0
                except ValueError:
                    pass
        previous_start, previous_duration = start, duration
    if len(capacities) < 4:
        raise ValueError(f"{name}: fewer than four positive capacity labels")
    capacity = np.asarray(capacities, float)
    return {
        "cond": name,
        "family": "NASA-classic-Bridge",
        "condition": experiment_group(name),
        "X_transition": np.asarray(features, np.float32),
        "U_protocol": np.asarray(protocols, np.float32),
        "bridge_design": bridge_design(protocols),
        "capacity": capacity,
        "cycle_index": np.asarray(cycle_index, int),
        "protocol_lookahead_seconds": PROTOCOL_LOOKAHEAD_SECONDS,
        "capacity_trace_used": False,
        "discharge_duration_used": False,
    }


def load_classic_bridge_cells(names=ALL_CELLS):
    paths = _paths()
    cells = []
    for name in names:
        cycles = loadmat(paths[name], simplify_cells=True)[name]["cycle"]
        cells.append(_extract_bridge(name, cycles))
    return cells


def load_pcoe_bridge_cells(names=None):
    """Map standardized NASA PCoE reference diagnostics to the common bridge API."""
    from data.battery_nasa_exposure import get_nasa_exposure_dataset
    from data.battery_nasa_pcoe import NASA_TARGETS

    names = NASA_TARGETS if names is None else names
    cells = []
    for name in names:
        source = get_nasa_exposure_dataset(name)
        exposure = np.asarray(source["X_exposure"], np.float32)
        masks = (exposure[:, -3:] > 0).astype(np.float32)
        transition = np.c_[exposure, masks, np.zeros((len(exposure), 3), np.float32)]
        protocol = reference_protocol(len(exposure))
        cells.append({
            "cond": "PCOE-" + name,
            "family": "NASA-PCoE-Bridge",
            "condition": source["condition"],
            "X_transition": transition.astype(np.float32),
            "U_protocol": protocol,
            "bridge_design": bridge_design(protocol),
            "capacity": np.asarray(source["capacity"], float),
            "cycle_index": np.asarray(source["cycle_index"], int),
            "protocol_lookahead_seconds": 0.0,
            "capacity_trace_used": False,
            "discharge_duration_used": False,
        })
    return cells


def external_rate_prior():
    """Robust normalized fade-rate prior from HAIRLAB and MIT physical cells.

    Only each cell's capacity sequence and true diagnostic-cycle gaps are used;
    incompatible curve coordinates are not pooled into the transition network.
    """
    from data.battery_external import (
        HAIRLAB_SOURCE, MIT_SOURCE, get_hairlab_dataset, get_mit_dataset,
    )

    rates = []
    for getter, names in ((get_hairlab_dataset, HAIRLAB_SOURCE),
                          (get_mit_dataset, MIT_SOURCE)):
        for name in names:
            cell = getter(name)
            capacity = np.asarray(cell["capacity"], float)
            cycle = np.asarray(cell["cycle_index"], float)
            if len(capacity) < 2 or capacity[0] <= 0:
                continue
            log_loss = np.maximum(np.log(capacity[0]) - np.log(
                np.maximum(capacity, 1e-8)), 0.0)
            gaps = np.maximum(np.diff(cycle), 1.0)
            positive = np.maximum(np.diff(np.maximum.accumulate(log_loss)), 0.0) / gaps
            rates.extend(positive[np.isfinite(positive)].tolist())
    rates = np.asarray(rates, float)
    if not len(rates):
        raise ValueError("external battery rate prior has no finite observations")
    return {
        "median": float(np.median(rates)),
        "q10": float(np.quantile(rates, 0.10)),
        "q90": float(np.quantile(rates, 0.90)),
        "n_increments": int(len(rates)),
    }


@dataclass(frozen=True)
class SupportAudit:
    n_cells: int
    n_observations: int
    within_cell_rank: int
    singular_values: tuple
    protocol_components: int
    component_sizes: tuple


def joint_protocol_key(row):
    """Coarse joint protocol used by the empirical support graph."""
    temperature = int(round(float(row[0]) / 5.0) * 5)
    current = round(float(row[2]) * 2.0) / 2.0
    cutoff = round(float(row[4]), 1)
    return temperature, current, cutoff


def transport_protocol_key(row):
    """Temperature/load regime relevant when target cutoff remains unchanged."""
    temperature = float(row[0])
    current = float(row[2])
    temperature_level = "cold" if temperature < 10 else "hot" if temperature > 35 else "room"
    if current < 0.6:
        load_level = "low"
    elif current < 1.2:
        load_level = "medium"
    elif current < 2.2:
        load_level = "high"
    else:
        load_level = "very_high"
    return temperature_level, load_level


def support_audit(cells):
    """Audit within-cell bridge rank and the cell--joint-protocol graph."""
    design = np.concatenate([bridge_design(c["U_protocol"]) for c in cells])
    centered = design.copy()
    offset = 0
    graph = {}

    def connect(left, right):
        graph.setdefault(left, set()).add(right)
        graph.setdefault(right, set()).add(left)

    for cell in cells:
        n = len(cell["capacity"])
        centered[offset:offset + n] -= centered[offset:offset + n].mean(0)
        offset += n
        cell_node = "cell:" + cell["cond"]
        for row in cell["U_protocol"]:
            connect(cell_node, "protocol:" + repr(joint_protocol_key(row)))
    singular = np.linalg.svd(centered, compute_uv=False)
    effective_tolerance = max(float(singular[0]) * 1e-3, 1e-8)
    seen, sizes = set(), []
    for node in graph:
        if node in seen:
            continue
        stack = [node]
        seen.add(node)
        size = 0
        while stack:
            current = stack.pop()
            if current.startswith("cell:"):
                size += 1
            for neighbor in graph[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        sizes.append(size)
    return SupportAudit(
        n_cells=len(cells),
        n_observations=sum(len(c["capacity"]) for c in cells),
        within_cell_rank=int(np.sum(singular > effective_tolerance)),
        singular_values=tuple(float(value) for value in singular),
        protocol_components=len(sizes),
        component_sizes=tuple(sorted(sizes, reverse=True)),
    )
