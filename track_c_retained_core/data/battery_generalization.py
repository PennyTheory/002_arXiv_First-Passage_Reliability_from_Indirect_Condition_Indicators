"""Causal battery diagnostics for in-domain and cross-batch generalization.

The locked v1 cohort intentionally excluded all capacity-like inputs.  This
module adds a separately versioned diagnostic-rich protocol: only measurements
available within the current charge cycle are admitted, while discharge
capacity labels, future cycles, record length, and end-of-life remain excluded.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import config as C
from data.battery_external import (
    FORMATION_SKIP, HAIRLAB_DIAGNOSTIC_STRIDE, HAIRLAB_ROOT, HAIRLAB_SPLITS,
    MIT_DIAGNOSTIC_STRIDE, MIT_FILES, MIT_SPLITS, _bundle, _cycle_features,
    _h5_array,
)


HAIRLAB_DIAGNOSTIC_CACHE = (
    Path(C.CACHE_DIR) / "hairlab_diagnostic_rich_eol_v2_cache.npz")
MIT_DIAGNOSTIC_CACHE = (
    Path(C.CACHE_DIR) / "mit_severson_diagnostic_rich_eol_v2_cache.npz")
DIAGNOSTIC_POINTS = 24


def _resample_on_time(values, time, n=DIAGNOSTIC_POINTS):
    values = np.asarray(values, float).reshape(-1)
    time = np.asarray(time, float).reshape(-1)
    finite = np.isfinite(values) & np.isfinite(time)
    values, time = values[finite], time[finite]
    if len(values) < 2:
        raise ValueError("diagnostic phase has fewer than two finite samples")
    order = np.argsort(time, kind="stable")
    values, time = values[order], time[order]
    unique, positions = np.unique(time, return_index=True)
    values = values[positions]
    if len(unique) < 2 or unique[-1] <= unique[0]:
        raise ValueError("diagnostic phase has no positive time span")
    grid = np.linspace(unique[0], unique[-1], int(n))
    return np.interp(grid, unique, values)


def charge_diagnostic_features(current, voltage, time, charge_capacity,
                               temperature=None):
    """Extract current-cycle charge diagnostics without reading the target."""
    arrays = [np.asarray(x, float).reshape(-1)
              for x in (current, voltage, time, charge_capacity)]
    if temperature is not None:
        arrays.append(np.asarray(temperature, float).reshape(-1))
    length = min(map(len, arrays))
    arrays = [x[:length] for x in arrays]
    finite = np.logical_and.reduce([np.isfinite(x) for x in arrays])
    arrays = [x[finite] for x in arrays]
    current, voltage, time, charge_capacity = arrays[:4]
    threshold = max(1e-8, 0.01 * float(np.max(np.abs(current))))
    mask = current > threshold
    if mask.sum() < 4:
        raise ValueError("charge phase has fewer than four samples")
    current = current[mask]
    voltage = voltage[mask]
    time = time[mask]
    charge_capacity = charge_capacity[mask]
    channels = [voltage, charge_capacity]
    if temperature is not None:
        channels.append(arrays[4][mask])
    curves = [_resample_on_time(channel, time) for channel in channels]
    duration = float(np.max(time) - np.min(time))
    throughput = float(np.max(charge_capacity) - np.min(charge_capacity))
    summaries = np.asarray([
        duration, throughput, float(np.mean(current)), float(np.std(current)),
        float(np.min(voltage)), float(np.max(voltage)),
    ])
    return np.concatenate(curves + [summaries]).astype(np.float32)


def _enhanced_bundle(base, diagnostics, protocol):
    out = dict(base)
    diagnostics = np.asarray(diagnostics, np.float32)
    if len(diagnostics) != len(out["X"]):
        raise ValueError(f"{out['cond']}: feature/diagnostic length mismatch")
    out["X_minimal"] = out["X"]
    out["X"] = np.concatenate([out["X"], diagnostics], axis=1)
    gaps = np.diff(out["cycle_index"], prepend=out["cycle_index"][0]).astype(float)
    gaps[0] = 1.0
    out["cycle_gap"] = gaps
    out["rate_per_cycle"] = out["delta"] / gaps
    out["feature_policy"] = protocol
    return out


def _save(path, bundles, raw_root, diagnostic_stride):
    store = {
        "protocol_version": "diagnostic_rich_eol_v2_2026-07-22",
        "raw_data_root": str(raw_root),
        "formation_skip": FORMATION_SKIP,
        "diagnostic_stride": diagnostic_stride,
        "current_cycle_only": True,
        "future_information_used": False,
    }
    for bundle in bundles:
        prefix = bundle["cond"] + "_"
        for key in ("X", "X_minimal", "W", "delta", "rate_per_cycle",
                    "capacity", "cycle_index", "cycle_gap"):
            store[prefix + key] = bundle[key]
        store[prefix + "role"] = bundle["role"]
        store[prefix + "feature_policy"] = bundle["feature_policy"]
        for key in ("cycle_life", "recorded_cycle_count",
                    "records_at_or_after_eol_excluded"):
            if key in bundle:
                store[prefix + key] = bundle[key]
        if "policy" in bundle:
            store[prefix + "policy"] = bundle["policy"]
    np.savez_compressed(path, **store)


def build_hairlab_diagnostic_cache(force=False):
    if HAIRLAB_DIAGNOSTIC_CACHE.exists() and not force:
        return
    bundles = []
    for role, names in HAIRLAB_SPLITS.items():
        for name in names:
            raw = pd.read_pickle(HAIRLAB_ROOT / f"{name}.pkl")[name]
            keys = sorted(set(raw["dq"]).intersection(raw["data"]))
            selected = keys[FORMATION_SKIP::HAIRLAB_DIAGNOSTIC_STRIDE]
            features, diagnostics, capacities, cycles = [], [], [], []
            for cycle in selected:
                frame = raw["data"][cycle]
                try:
                    features.append(_cycle_features(
                        frame["Current (mA)"], frame["Voltage (V)"]))
                    diagnostics.append(charge_diagnostic_features(
                        frame["Current (mA)"], frame["Voltage (V)"],
                        frame["Time (s)"], frame["Capacity (mAh)"]))
                except ValueError:
                    continue
                capacities.append(float(raw["dq"][cycle]))
                cycles.append(int(cycle))
            base = _bundle(name, role, features, capacities, cycles,
                           "HAIRLAB-diagnostic-rich")
            bundle = _enhanced_bundle(
                base, diagnostics,
                "current_charge_voltage_capacity_time_no_discharge_or_future")
            bundles.append(bundle)
            print(f"[hairlab-rich-cache] {name}: {role}, n={len(bundle['W'])}",
                  flush=True)
    _save(HAIRLAB_DIAGNOSTIC_CACHE, bundles, HAIRLAB_ROOT,
          HAIRLAB_DIAGNOSTIC_STRIDE)


def _decode_h5_text(handle, reference):
    values = np.asarray(handle[reference]).reshape(-1)
    return "".join(chr(int(value)) for value in values if int(value))


def _eol_boundary_metadata(recorded_cycle_count, cycle_life):
    """Return the exclusive pre-EOL stop and the number omitted thereafter."""
    pre_eol_stop = max(FORMATION_SKIP + 1, int(cycle_life) - 1)
    return pre_eol_stop, max(0, int(recorded_cycle_count) - pre_eol_stop)


def _mit_diagnostic_cell(handle, prefix, index, role):
    batch = handle["batch"]
    summary = handle[batch["summary"][index, 0]]
    cycles = handle[batch["cycles"][index, 0]]
    capacity = np.asarray(summary["QDischarge"], float).reshape(-1)
    raw_life = np.asarray(handle[batch["cycle_life"][index, 0]], float).reshape(-1)[0]
    if not np.isfinite(raw_life):
        raise ValueError(f"{prefix}{index}: non-finite cycle life")
    cycle_life = int(raw_life)
    pre_eol_stop, excluded = _eol_boundary_metadata(len(capacity), cycle_life)
    eol_stop = min(len(capacity), pre_eol_stop)
    retained = np.arange(FORMATION_SKIP, eol_stop,
                         MIT_DIAGNOSTIC_STRIDE, dtype=int)
    features, diagnostics, capacities, cycle_index = [], [], [], []
    for position in retained:
        if position >= cycles["I"].shape[0] or not np.isfinite(capacity[position]):
            continue
        try:
            current = _h5_array(handle, cycles["I"][position, 0])
            voltage = _h5_array(handle, cycles["V"][position, 0])
            temperature = _h5_array(handle, cycles["T"][position, 0])
            time = _h5_array(handle, cycles["t"][position, 0])
            charge_capacity = _h5_array(handle, cycles["Qc"][position, 0])
            features.append(_cycle_features(current, voltage, temperature))
            diagnostics.append(charge_diagnostic_features(
                current, voltage, time, charge_capacity, temperature))
        except (ValueError, TypeError):
            continue
        capacities.append(float(capacity[position]))
        cycle_index.append(int(position + 1))
    base = _bundle(f"{prefix}{index}", role, features, capacities,
                   cycle_index, "MIT-Severson-diagnostic-rich")
    bundle = _enhanced_bundle(
        base, diagnostics,
        "current_charge_voltage_capacity_time_temperature_no_discharge_or_future")
    bundle["cycle_life"] = cycle_life
    bundle["recorded_cycle_count"] = len(capacity)
    bundle["records_at_or_after_eol_excluded"] = excluded
    bundle["policy"] = _decode_h5_text(
        handle, batch["policy_readable"][index, 0])
    return bundle


def build_mit_diagnostic_cache(force=False):
    if MIT_DIAGNOSTIC_CACHE.exists() and not force:
        with np.load(MIT_DIAGNOSTIC_CACHE) as cached:
            if "b0_records_at_or_after_eol_excluded" in cached:
                return
    by_prefix = {prefix: {} for prefix in MIT_FILES}
    for role, names in MIT_SPLITS.items():
        for name in names:
            by_prefix[name[0]][int(name[1:])] = role
    bundles = []
    for prefix, path in MIT_FILES.items():
        with h5py.File(path, "r") as handle:
            for index, role in sorted(by_prefix[prefix].items()):
                bundle = _mit_diagnostic_cell(handle, prefix, index, role)
                bundles.append(bundle)
                print(f"[mit-rich-cache] {bundle['cond']}: {role}, "
                      f"n={len(bundle['W'])}", flush=True)
    _save(MIT_DIAGNOSTIC_CACHE, bundles, Path(next(iter(MIT_FILES.values()))).parent,
          MIT_DIAGNOSTIC_STRIDE)


def _load(name, splits, cache, builder, family):
    role = next((role for role, names in splits.items() if name in names), None)
    if role is None:
        raise KeyError(name)
    builder()
    with np.load(cache) as data:
        prefix = name + "_"
        out = {
            "cond": name, "role": role, "family": family,
            "state_definition": "causal_running_max_capacity_loss",
        }
        for key in ("X", "X_minimal", "W", "delta", "rate_per_cycle",
                    "capacity", "cycle_index", "cycle_gap"):
            out[key] = np.asarray(data[prefix + key])
        out["feature_policy"] = str(data[prefix + "feature_policy"])
        for key in ("cycle_life", "recorded_cycle_count",
                    "records_at_or_after_eol_excluded", "policy"):
            if prefix + key in data:
                out[key] = data[prefix + key].item()
        out["W0"] = float(out["W"][0])
        return out


def get_hairlab_diagnostic_dataset(name):
    return _load(name, HAIRLAB_SPLITS, HAIRLAB_DIAGNOSTIC_CACHE,
                 build_hairlab_diagnostic_cache, "HAIRLAB-diagnostic-rich")


def get_mit_diagnostic_dataset(name):
    return _load(name, MIT_SPLITS, MIT_DIAGNOSTIC_CACHE,
                 build_mit_diagnostic_cache, "MIT-Severson-diagnostic-rich")
