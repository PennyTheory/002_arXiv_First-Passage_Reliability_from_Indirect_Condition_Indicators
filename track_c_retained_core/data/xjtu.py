"""Frozen external XJTU trajectory cohort with the FEMTO-v3 state definition."""
from __future__ import annotations

import glob
import os

import numpy as np

import config as C
from drift.features import cut_features, feature_names


ROOT = os.path.join(C.EXTERNAL_DATA_ROOT,
                    "07_XJTU-SY_Bearing_Datasets", "Data",
                    "XJTU-SY_Bearing_Datasets")
CONDITIONS = {1: "35Hz12kN", 2: "37.5Hz11kN", 3: "40Hz10kN"}
SOURCE_NAMES = ("X1_1", "X2_1", "X3_1")
VALIDATION_NAMES = ("X1_2", "X2_2", "X3_2")
CALIBRATION_NAMES = ("X1_3", "X1_4", "X2_3", "X2_4", "X3_3", "X3_4")
TARGET_NAMES = ("X1_5", "X2_5", "X3_5")
SPLITS = {
    "source": SOURCE_NAMES,
    "validation": VALIDATION_NAMES,
    "calibration": CALIBRATION_NAMES,
    "target": TARGET_NAMES,
}
BASELINE_WINDOWS = 20
CACHE = os.path.join(C.CACHE_DIR, "xjtu_frozen_log_energy_v1_cache.npz")


def _directory(name):
    condition, replicate = (int(value) for value in name[1:].split("_"))
    return os.path.join(ROOT, CONDITIONS[condition],
                        f"Bearing{condition}_{replicate}")


def _number(path):
    return int(os.path.splitext(os.path.basename(path))[0])


def build_cache(force=False):
    if os.path.exists(CACHE) and not force:
        return
    store = {"protocol_version": "v1_frozen_before_target_unlock",
             "baseline_windows": BASELINE_WINDOWS}
    for role, names in SPLITS.items():
        for name in names:
            files = sorted(glob.glob(os.path.join(_directory(name), "*.csv")),
                           key=_number)
            if len(files) < BASELINE_WINDOWS:
                raise ValueError(f"{name} has only {len(files)} windows")
            features, signals, rms = [], [], []
            for path in files:
                signal = np.loadtxt(path, delimiter=",", skiprows=1,
                                    dtype=np.float32)
                if signal.ndim != 2 or signal.shape[1] != 2:
                    raise ValueError(f"Unexpected XJTU file {path}: {signal.shape}")
                features.append(cut_features(signal, C.N_FREQ_BANDS))
                rms.append(float(np.sqrt(np.mean(signal**2))))
                edges = np.linspace(0, len(signal), 129).astype(int)
                pooled = np.stack([
                    signal[edges[i]:edges[i + 1]].mean(axis=0)
                    for i in range(128)], axis=0)
                signals.append(pooled.astype(np.float32))
            energy = np.asarray(rms, float)**2
            baseline = float(np.median(energy[:BASELINE_WINDOWS]) + 1e-12)
            rate = np.maximum(np.log(np.maximum(energy / baseline, 1e-12)), 0.0)
            rate[0] = 0.0
            state = np.cumsum(rate)
            if state[-1] <= 0:
                raise ValueError(f"No positive state span for {name}")
            prefix = f"{name}_"
            store[prefix + "X"] = np.stack(features)
            store[prefix + "S"] = np.stack(signals)
            store[prefix + "W"] = state
            store[prefix + "rate"] = rate
            store[prefix + "rms"] = np.asarray(rms)
            store[prefix + "baseline_energy"] = baseline
            store[prefix + "role"] = role
            print(f"[xjtu-cache] {name}: {role}, n={len(files)}", flush=True)
    np.savez_compressed(CACHE, **store)
    print("[xjtu-cache] saved", CACHE, flush=True)


def get_xjtu_dataset(name):
    role = next((role for role, names in SPLITS.items() if name in names), None)
    if role is None:
        raise KeyError(name)
    build_cache()
    data = np.load(CACHE)
    prefix = f"{name}_"
    state = data[prefix + "W"]
    delta = np.zeros_like(state)
    delta[1:] = np.diff(state)
    condition = int(name[1])
    return {
        "cond": name, "role": role, "condition": condition,
        "X": data[prefix + "X"], "S": data[prefix + "S"],
        "W": state, "delta": delta, "W0": float(state[0]),
        "baseline_windows": BASELINE_WINDOWS,
        "signal_norm": "source_global",
        "stage": np.minimum((state / 34).astype(int), 2),
        "feature_names": feature_names(["Channel_1", "Channel_2"],
                                         C.N_FREQ_BANDS),
    }
