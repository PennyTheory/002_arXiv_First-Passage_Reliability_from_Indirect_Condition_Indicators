"""Locked HAIRLAB and MIT battery cohorts with leakage-safe curve features."""
from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import config as C


DATA_ROOT = Path(C.EXTERNAL_DATA_ROOT)


def _hairlab_candidates():
    configured = os.environ.get("DRIFT_HAIRLAB_ROOT")
    candidates = [DATA_ROOT / "HAIRLAB"]
    if configured:
        candidates.insert(0, Path(configured).expanduser())
    return tuple(candidates)


def _resolve_hairlab_root(require=True):
    """Resolve raw data lazily so code-only review packages remain importable."""
    candidates = _hairlab_candidates()
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.pkl")):
            return candidate
    if not require:
        return candidates[0]
    searched = "\n  - ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "HAIRLAB raw PKL files were not found. Set DRIFT_HAIRLAB_ROOT or place "
        "the cohort at a listed path. Searched:\n  - " + searched)


HAIRLAB_ROOT = _resolve_hairlab_root(require=False)
MIT_ROOT = Path(os.environ.get(
    "DRIFT_MIT_ROOT",
    DATA_ROOT / "16_MIT_Severson" / "batchdata_updated_struct_errorcorrect",
)).expanduser()
HAIRLAB_CACHE = Path(C.CACHE_DIR) / "hairlab_locked_curve_shape_v1_cache.npz"
MIT_CACHE = Path(C.CACHE_DIR) / "mit_severson_locked_curve_shape_v1_cache.npz"

RESAMPLE_POINTS = 16
FORMATION_SKIP = 9
HAIRLAB_DIAGNOSTIC_STRIDE = 20
MIT_DIAGNOSTIC_STRIDE = 5

HAIRLAB_PILOTS = ("1-1", "5-1", "10-8")


# Frozen before target outcomes were inspected. These identifiers must not depend
# on which raw files happen to be mounted when the module is imported.
HAIRLAB_SOURCE = (
    "1-2", "1-3", "1-4", "1-5", "1-6", "1-7", "1-8",
    "2-2", "2-3", "2-4", "2-5", "2-6", "2-7", "2-8",
    "3-1", "3-2", "3-3", "3-4", "3-5", "3-6", "3-7", "3-8",
    "4-1", "4-2", "4-3", "4-4", "4-5", "4-6", "4-7", "4-8",
)
HAIRLAB_VALIDATION = ("5-2", "5-3", "5-4", "5-5", "5-6", "5-7")
HAIRLAB_CALIBRATION = (
    "6-1", "6-2", "6-3", "6-4", "6-5", "6-6", "6-8",
    "7-1", "7-2", "7-3", "7-4", "7-5", "7-6", "7-7", "7-8",
    "8-1", "8-2", "8-3", "8-4", "8-5", "8-6", "8-7", "8-8",
)
HAIRLAB_TARGET = (
    "9-1", "9-2", "9-3", "9-4", "9-5", "9-6", "9-7", "9-8",
    "10-1", "10-2", "10-3", "10-4", "10-5", "10-6", "10-7",
)
HAIRLAB_SPLITS = {
    "source": HAIRLAB_SOURCE,
    "validation": HAIRLAB_VALIDATION,
    "calibration": HAIRLAB_CALIBRATION,
    "target": HAIRLAB_TARGET,
}

MIT_FILES = {
    "a": MIT_ROOT / "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    "b": MIT_ROOT / "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    "c": MIT_ROOT / "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
}
MIT_SOURCE_EXCLUDED = {0, 1, 2, 3, 4, 8, 10, 12, 13, 22}
MIT_VALIDATION_EXCLUDED = {7, 8, 9, 15, 16}
MIT_BATCH3_EXCLUDED = {2, 23, 32, 37, 38, 39}
MIT_SOURCE = tuple(f"a{i}" for i in range(46) if i not in MIT_SOURCE_EXCLUDED)
MIT_VALIDATION = tuple(f"b{i}" for i in range(48) if i not in MIT_VALIDATION_EXCLUDED)
_MIT_BATCH3_RETAINED = tuple(f"c{i}" for i in range(46) if i not in MIT_BATCH3_EXCLUDED)
MIT_CALIBRATION = _MIT_BATCH3_RETAINED[0::2]
MIT_TARGET = _MIT_BATCH3_RETAINED[1::2]
MIT_SPLITS = {
    "source": MIT_SOURCE,
    "validation": MIT_VALIDATION,
    "calibration": MIT_CALIBRATION,
    "target": MIT_TARGET,
}


def _resample(values, n=RESAMPLE_POINTS):
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError("curve phase has fewer than two finite samples")
    return np.interp(np.linspace(0.0, 1.0, n),
                     np.linspace(0.0, 1.0, len(values)), values)


def _channel_features(values):
    curve = _resample(values)
    scale = max(float(np.ptp(curve)), 1e-12)
    shape = (curve - curve.mean()) / scale
    summaries = np.asarray([
        curve.mean(), scale, np.mean(np.abs(np.diff(curve))),
        np.sqrt(np.mean(np.diff(curve) ** 2)),
    ])
    return np.concatenate([curve, shape, summaries])


def _cycle_features(current, voltage, temperature=None):
    current = np.asarray(current, dtype=float).reshape(-1)
    voltage = np.asarray(voltage, dtype=float).reshape(-1)
    n = min(len(current), len(voltage))
    arrays = [current[:n], voltage[:n]]
    if temperature is not None:
        temperature = np.asarray(temperature, dtype=float).reshape(-1)
        n = min(n, len(temperature))
        arrays = [a[:n] for a in arrays] + [temperature[:n]]
    current = arrays[0]
    finite = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    arrays = [a[finite] for a in arrays]
    current = arrays[0]
    nonzero = np.abs(current) > max(1e-8, 0.01 * float(np.nanmax(np.abs(current))))
    positive = np.logical_and(current > 0, nonzero)
    negative = np.logical_and(current < 0, nonzero)
    if min(positive.sum(), negative.sum()) < 2:
        midpoint = len(current) // 2
        positive = np.arange(len(current)) < midpoint
        negative = ~positive
    features = []
    for mask in (positive, negative):
        for values in arrays:
            features.append(_channel_features(values[mask]))
    return np.concatenate(features).astype(np.float32)


def _bundle(name, role, features, capacities, cycle_index, family):
    features = np.asarray(features, dtype=np.float32)
    capacities = np.asarray(capacities, dtype=float)
    cycle_index = np.asarray(cycle_index, dtype=int)
    if len(capacities) < 20 or not np.all(np.isfinite(capacities)):
        raise ValueError(f"{family}/{name}: insufficient finite diagnostics")
    loss = np.maximum(float(capacities[0]) - capacities, 0.0)
    state = np.maximum.accumulate(loss)
    if state[-1] <= 0:
        raise ValueError(f"{family}/{name}: no positive capacity-loss span")
    delta = np.zeros_like(state)
    delta[1:] = np.diff(state)
    return {
        "cond": name, "role": role, "family": family, "X": features,
        "W": state, "delta": delta, "W0": float(state[0]),
        "capacity": capacities, "cycle_index": cycle_index,
        "state_definition": "causal_running_max_capacity_loss",
        "feature_policy": "fixed_rank_curve_shape_no_capacity_time_or_index",
    }


def _save_bundles(path, bundles, protocol_version, diagnostic_stride,
                  raw_data_root):
    store = {
        "protocol_version": protocol_version,
        "resample_points": RESAMPLE_POINTS,
        "formation_skip": FORMATION_SKIP,
        "diagnostic_stride": int(diagnostic_stride),
        "raw_data_root": str(raw_data_root),
    }
    for bundle in bundles:
        prefix = bundle["cond"] + "_"
        for key in ("X", "W", "delta", "capacity", "cycle_index"):
            store[prefix + key] = bundle[key]
        store[prefix + "role"] = bundle["role"]
    np.savez_compressed(path, **store)


def build_hairlab_cache(force=False):
    if HAIRLAB_CACHE.exists() and not force:
        return
    root = _resolve_hairlab_root()
    bundles = []
    for role, names in HAIRLAB_SPLITS.items():
        for name in names:
            raw = pd.read_pickle(root / f"{name}.pkl")[name]
            keys = sorted(set(raw["dq"]).intersection(raw["data"]))
            selected = keys[FORMATION_SKIP::HAIRLAB_DIAGNOSTIC_STRIDE]
            features, capacities, cycles = [], [], []
            for cycle in selected:
                frame = raw["data"][cycle]
                try:
                    features.append(_cycle_features(
                        frame["Current (mA)"].to_numpy(),
                        frame["Voltage (V)"].to_numpy()))
                except ValueError:
                    continue
                capacities.append(float(raw["dq"][cycle]))
                cycles.append(int(cycle))
            bundle = _bundle(name, role, features, capacities, cycles, "HAIRLAB-locked")
            bundles.append(bundle)
            print(f"[hairlab-cache] {name}: {role}, n={len(bundle['W'])}", flush=True)
    _save_bundles(HAIRLAB_CACHE, bundles,
                  "locked_2026-07-22_before_full_outcomes",
                  HAIRLAB_DIAGNOSTIC_STRIDE, root)
    print("[hairlab-cache] saved", HAIRLAB_CACHE, flush=True)


def _h5_array(handle, reference):
    return np.asarray(handle[reference], dtype=float).reshape(-1)


def _mit_cell(handle, prefix, index, role):
    batch = handle["batch"]
    summary = handle[batch["summary"][index, 0]]
    cycles = handle[batch["cycles"][index, 0]]
    capacity = np.asarray(summary["QDischarge"], dtype=float).reshape(-1)
    retained = np.arange(FORMATION_SKIP, len(capacity), MIT_DIAGNOSTIC_STRIDE, dtype=int)
    features, capacities, cycle_index = [], [], []
    for position in retained:
        if position >= cycles["I"].shape[0] or not np.isfinite(capacity[position]):
            continue
        try:
            feature = _cycle_features(
                _h5_array(handle, cycles["I"][position, 0]),
                _h5_array(handle, cycles["V"][position, 0]),
                _h5_array(handle, cycles["T"][position, 0]))
        except (ValueError, TypeError):
            continue
        features.append(feature)
        capacities.append(float(capacity[position]))
        cycle_index.append(int(position + 1))
    return _bundle(f"{prefix}{index}", role, features, capacities,
                   cycle_index, "MIT-Severson-locked")


def build_mit_cache(force=False):
    if MIT_CACHE.exists() and not force:
        return
    bundles = []
    by_prefix = {prefix: {} for prefix in MIT_FILES}
    for role, names in MIT_SPLITS.items():
        for name in names:
            by_prefix[name[0]][int(name[1:])] = role
    for prefix, path in MIT_FILES.items():
        with h5py.File(path, "r") as handle:
            for index, role in sorted(by_prefix[prefix].items()):
                bundle = _mit_cell(handle, prefix, index, role)
                bundles.append(bundle)
                print(f"[mit-cache] {bundle['cond']}: {role}, n={len(bundle['W'])}",
                      flush=True)
    _save_bundles(MIT_CACHE, bundles,
                  "locked_2026-07-22_before_batch3_outcomes",
                  MIT_DIAGNOSTIC_STRIDE, MIT_ROOT)
    print("[mit-cache] saved", MIT_CACHE, flush=True)


def _get_dataset(name, splits, cache, builder, family):
    role = next((role for role, names in splits.items() if name in names), None)
    if role is None:
        raise KeyError(name)
    builder()
    with np.load(cache) as data:
        prefix = name + "_"
        return {
            "cond": name, "role": role, "family": family,
            "X": np.asarray(data[prefix + "X"], dtype=np.float32),
            "W": np.asarray(data[prefix + "W"], dtype=float),
            "delta": np.asarray(data[prefix + "delta"], dtype=float),
            "W0": float(data[prefix + "W"][0]),
            "capacity": np.asarray(data[prefix + "capacity"], dtype=float),
            "cycle_index": np.asarray(data[prefix + "cycle_index"], dtype=int),
            "state_definition": "causal_running_max_capacity_loss",
            "feature_policy": "fixed_rank_curve_shape_no_capacity_time_or_index",
        }


def get_hairlab_dataset(name):
    return _get_dataset(name, HAIRLAB_SPLITS, HAIRLAB_CACHE,
                        build_hairlab_cache, "HAIRLAB-locked")


def get_mit_dataset(name):
    return _get_dataset(name, MIT_SPLITS, MIT_CACHE,
                        build_mit_cache, "MIT-Severson-locked")
