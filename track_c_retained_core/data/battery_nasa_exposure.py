"""Post-unlock physical-exposure features for NASA PCoE diagnostics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

import config as C
from data.battery_nasa_pcoe import (
    NASA_TARGETS, _capacity_ah, _raw_paths, get_nasa_pcoe_dataset,
)


EXPOSURE_CACHE = Path(C.CACHE_DIR) / "nasa_pcoe_postunlock_exposure_v1.npz"
PHASES = ("discharge", "charge", "rest")


def _phase(comment):
    if comment == "discharge (random walk)":
        return 0
    if ("charge" in comment and "reference" not in comment and
            "pulsed" not in comment and "low current" not in comment):
        return 1
    if ("rest" in comment and "reference" not in comment and
            "pulsed" not in comment):
        return 2
    return None


def _step_statistics(step):
    arrays = [np.asarray(step.get(key, []), float).reshape(-1)
              for key in ("relativeTime", "current", "voltage", "temperature")]
    length = min(map(len, arrays), default=0)
    time, current, voltage, temperature = [values[:length] for values in arrays]
    finite = (np.isfinite(time) & np.isfinite(current) &
              np.isfinite(voltage) & np.isfinite(temperature))
    time, current, voltage, temperature = [
        values[finite] for values in (time, current, voltage, temperature)]
    if len(time) < 2:
        raise ValueError("operational step has fewer than two finite samples")
    order = np.argsort(time, kind="stable")
    time, current, voltage, temperature = [
        values[order] for values in (time, current, voltage, temperature)]
    duration = max(float(time[-1] - time[0]), 0.0) / 3600.0
    charge = abs(float(np.trapezoid(current, time))) / 3600.0
    energy = abs(float(np.trapezoid(current * voltage, time))) / 3600.0
    thermal = float(np.trapezoid(np.exp(np.clip(
        (temperature - 25.0) / 15.0, -3.0, 3.0)), time)) / 3600.0
    return np.asarray([
        charge, energy, duration, thermal,
        charge * float(np.mean(np.abs(current))),
        charge * float(np.std(current)),
        charge * float(np.mean(voltage)),
        charge * float(np.mean(temperature)),
    ])


def _extract_exposure(steps, cycle_index):
    exposure = 0
    totals = np.zeros((len(PHASES), 8), float)
    counts = np.zeros(len(PHASES), float)
    by_exposure = {}
    discharge_events = single_sign_events = 0
    for step in steps:
        comment = str(step.get("comment", ""))
        if comment == "discharge (random walk)":
            exposure += 1
            current = np.asarray(step.get("current", []), float).reshape(-1)
            current = current[np.isfinite(current)]
            if len(current):
                threshold = max(1e-8, 0.01 * float(np.max(np.abs(current))))
                positive = int(np.sum(current > threshold))
                negative = int(np.sum(current < -threshold))
                discharge_events += 1
                single_sign_events += int(min(positive, negative) < 2)
        phase = _phase(comment)
        if phase is not None:
            try:
                totals[phase] += _step_statistics(step)
                counts[phase] += 1.0
            except ValueError:
                pass
        if comment != "reference discharge" or exposure <= 0:
            continue
        try:
            _capacity_ah(step)
        except (TypeError, ValueError):
            continue
        if exposure not in by_exposure:
            by_exposure[exposure] = np.r_[totals.reshape(-1), counts]
            totals.fill(0.0)
            counts.fill(0.0)
    missing = [int(index) for index in cycle_index if int(index) not in by_exposure]
    if missing:
        raise ValueError(f"missing interval exposure summaries: {missing}")
    features = np.asarray([by_exposure[int(index)] for index in cycle_index])
    return np.log1p(np.maximum(features, 0.0)).astype(np.float32), {
        "discharge_events": discharge_events,
        "single_sign_discharge_events": single_sign_events,
    }


def build_nasa_exposure_cache(force=False):
    if EXPOSURE_CACHE.exists() and not force:
        return EXPOSURE_CACHE
    paths = _raw_paths()
    store = {"protocol": "postunlock_interval_exposure_v1"}
    for name in NASA_TARGETS:
        base = get_nasa_pcoe_dataset(name)
        steps = loadmat(paths[name], simplify_cells=True)["data"]["step"]
        features, audit = _extract_exposure(steps, base["cycle_index"])
        store[name + "_X_exposure"] = features
        for key, value in audit.items():
            store[name + "_" + key] = value
        print(f"[nasa-exposure] {name}: {features.shape}", flush=True)
    np.savez_compressed(EXPOSURE_CACHE, **store)
    return EXPOSURE_CACHE


def get_nasa_exposure_dataset(name):
    if name not in NASA_TARGETS:
        raise KeyError(name)
    build_nasa_exposure_cache()
    cell = dict(get_nasa_pcoe_dataset(name))
    with np.load(EXPOSURE_CACHE) as cached:
        cell["X_exposure"] = np.asarray(cached[name + "_X_exposure"])
        cell["discharge_events"] = int(cached[name + "_discharge_events"])
        cell["single_sign_discharge_events"] = int(
            cached[name + "_single_sign_discharge_events"])
    # Each row summarizes one complete inter-diagnostic interval.
    cell["cycle_gap"] = np.ones(len(cell["W"]), float)
    cell["rate_per_cycle"] = np.asarray(cell["delta"], float)
    cell["feature_policy"] = "postunlock_prior_interval_charge_energy_thermal_dose"
    return cell
