"""Locked causal CET loader for the NASA classic battery-aging cohorts."""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import config as C
from data.battery_nasa_exposure import _step_statistics


ROOT = Path(C.EXTERNAL_DATA_ROOT) / "14_NASA" / "02_Battery_Data_Set"
CACHE = Path(C.CACHE_DIR) / "nasa_classic_cet_final_lock_v1.npz"
PROTOCOL = (Path(C.PKG_DIR) / "protocols" /
            "CET_DRIFT_NASA_CLASSIC_FINAL_LOCK_2026-07-22.md")
PROTOCOL_SHA256 = "0132ea78300471245ccf3208e685b687876a8ee2a4db5ff5a9e94de43b707564"
RAW_AGGREGATE_SHA256 = "fab96432df0dad380123f733452729941efd24cb27b063cbddafcd634c41fb76"

ADAPTATION = tuple(["B0005", "B0006", "B0007", "B0018"] +
                   [f"B{i:04d}" for i in range(25, 33)])
VALIDATION = ("B0033", "B0034", "B0036")
TARGETS = tuple([f"B{i:04d}" for i in (38, 39, 40)] +
                [f"B{i:04d}" for i in range(41, 57)])
STRUCTURALLY_UNAVAILABLE = ("B0052",)
EVALUABLE_TARGETS = tuple(name for name in TARGETS
                          if name not in STRUCTURALLY_UNAVAILABLE)
ALL_CELLS = ADAPTATION + VALIDATION + TARGETS


def experiment_group(name):
    index = int(name[1:])
    if index in (5, 6, 7, 18): return "room_2A_baseline"
    if 25 <= index <= 28: return "room_square_wave_4A"
    if 29 <= index <= 32: return "43C_4A"
    if index in (33, 34, 36): return "room_fixed_load"
    if 38 <= index <= 40: return "mixed_temperature_load"
    if 41 <= index <= 44: return "4C_mixed_load"
    if 45 <= index <= 48: return "4C_1A"
    if 49 <= index <= 52: return "4C_2A_interrupted"
    if 53 <= index <= 56: return "4C_2A_eol"
    raise KeyError(name)


def _sha(path):
    digest = hashlib.sha256(); digest.update(path.read_bytes()); return digest.hexdigest()


def _paths():
    found = {}
    for path in ROOT.glob("*/*.mat"):
        if path.stem in found:
            if path.stem not in {f"B{i:04d}" for i in range(25, 29)}:
                raise ValueError(f"unexpected duplicate: {path.stem}")
            continue
        found[path.stem] = path
    # Prefer the complete 25--44 directory for the four duplicated files.
    complete = ROOT / "3_BatteryAgingARC_25-44"
    for index in range(25, 29):
        found[f"B{index:04d}"] = complete / f"B{index:04d}.mat"
    if set(found) != set(ALL_CELLS):
        raise ValueError(f"NASA classic cells mismatch: {sorted(set(found)^set(ALL_CELLS))}")
    return found


def _aggregate_hash(paths):
    lines = [f"{_sha(paths[name])}  {name}.mat\n" for name in sorted(paths)]
    return hashlib.sha256("".join(lines).encode("ascii")).hexdigest()


def verify_locked_inputs():
    if _sha(PROTOCOL) != PROTOCOL_SHA256:
        raise RuntimeError("NASA classic CET protocol hash mismatch")
    paths = _paths()
    if _aggregate_hash(paths) != RAW_AGGREGATE_SHA256:
        raise RuntimeError("NASA classic raw aggregate hash mismatch")
    return paths


def _datetime(value):
    values = np.asarray(value, float).reshape(-1)
    if len(values) < 6:
        return None
    second = int(values[5]); microsecond = int(round((values[5] - second) * 1e6))
    try:
        return datetime(*(int(x) for x in values[:5]), second, microsecond)
    except ValueError:
        return None


def _operation_step(cycle):
    data = cycle["data"]
    return {"relativeTime": data.get("Time", []),
            "current": data.get("Current_measured", []),
            "voltage": data.get("Voltage_measured", []),
            "temperature": data.get("Temperature_measured", [])}


def _rest_statistics(hours, temperature):
    values = np.zeros(8, float)
    values[2] = max(float(hours), 0.0)
    values[3] = values[2] * np.exp(np.clip((float(temperature) - 25.0) / 15.0, -3, 3))
    return values


def _extract(name, cycles, role):
    totals = np.zeros((3, 8), float); counts = np.zeros(3, float)
    features, capacities, cycle_index = [], [], []
    previous_start = None; previous_duration = 0.0
    label_number = 0
    for cycle in cycles:
        start = _datetime(cycle.get("time", []))
        ambient = float(np.asarray(cycle.get("ambient_temperature", 25.0)).reshape(-1)[0])
        if start is not None and previous_start is not None:
            gap = (start - (previous_start + timedelta(hours=previous_duration))).total_seconds()/3600
            if 0 < gap < 24 * 30:
                totals[2] += _rest_statistics(gap, ambient); counts[2] += 1
        kind = str(cycle.get("type", ""))
        duration = 0.0
        if kind in ("charge", "discharge"):
            step = _operation_step(cycle)
            time = np.asarray(step["relativeTime"], float).reshape(-1)
            if len(time) >= 2 and np.all(np.isfinite(time[[0, -1]])):
                duration = max(float(time[-1] - time[0]), 0.0) / 3600
        if kind == "charge":
            try:
                totals[1] += _step_statistics(step); counts[1] += 1
            except ValueError:
                pass
        elif kind == "discharge":
            capacity = np.asarray(cycle["data"].get("Capacity", np.nan), float).reshape(-1)
            if len(capacity) and np.isfinite(capacity[0]) and capacity[0] > 0:
                features.append(np.r_[totals.reshape(-1), counts])
                capacities.append(float(capacity[0])); cycle_index.append(label_number)
                label_number += 1
                totals.fill(0.0); counts.fill(0.0)
                # Current discharge becomes past exposure only for the next label.
                try:
                    totals[0] += _step_statistics(step); counts[0] += 1
                except ValueError:
                    pass
        previous_start, previous_duration = start, duration
    if len(capacities) < 5:
        raise ValueError(f"{name}: fewer than five discharge labels")
    x = np.asarray(features, float)
    masks = (x[:, -3:] > 0).astype(float)
    x = np.c_[np.log1p(np.maximum(x, 0.0)), masks].astype(np.float32)
    capacity = np.asarray(capacities, float)
    loss = 100.0 * np.maximum(capacity[0] - capacity, 0.0) / capacity[0]
    state = np.maximum.accumulate(loss)
    return {"cond": name, "family": "NASA-classic-CET", "role": role,
            "condition": experiment_group(name), "X_cet": x, "capacity": capacity, "W": state,
            "delta_percent": np.r_[0.0, np.diff(state)],
            "cycle_index": np.asarray(cycle_index, int),
            "current_discharge_used_for_own_label": False}


def build_cache(force=False):
    if CACHE.exists() and not force:
        return CACHE
    paths = verify_locked_inputs(); store = {"protocol_sha256": PROTOCOL_SHA256}
    for name in ALL_CELLS:
        role = "adaptation" if name in ADAPTATION else "validation" if name in VALIDATION else "target"
        raw = loadmat(paths[name], simplify_cells=True)[name]["cycle"]
        try:
            cell = _extract(name, raw, role)
        except ValueError:
            if name not in STRUCTURALLY_UNAVAILABLE:
                raise
            store[name + "_role"] = role
            store[name + "_unavailable_reason"] = "fewer_than_five_finite_positive_capacities"
            print(f"[nasa-classic-cet] {name}: structurally unavailable", flush=True)
            continue
        for key in ("X_cet", "capacity", "W", "delta_percent", "cycle_index"):
            store[name + "_" + key] = cell[key]
        store[name + "_role"] = role
        print(f"[nasa-classic-cet] {name}: role={role}, n={len(cell['W'])}", flush=True)
    np.savez_compressed(CACHE, **store)
    return CACHE


def get_dataset(name):
    if name not in ALL_CELLS:
        raise KeyError(name)
    build_cache()
    with np.load(CACHE) as data:
        role = str(data[name + "_role"])
        return {"cond": name, "family": "NASA-classic-CET", "role": role,
                "condition": experiment_group(name),
                **{key: np.asarray(data[name + "_" + key]) for key in
                   ("X_cet", "capacity", "W", "delta_percent", "cycle_index")},
                "current_discharge_used_for_own_label": False}
