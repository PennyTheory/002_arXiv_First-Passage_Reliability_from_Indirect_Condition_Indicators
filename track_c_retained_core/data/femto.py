"""FEMTO/PRONOSTIA external monotone-state benchmark loader.

The state is cumulative positive log-energy exposure above a fixed early-run
baseline.  The logarithm makes the state robust to multiplicative amplitude
spikes without a fitted clipping threshold.  It is an auditable state derived
from recorded signals, not a claim of direct physical ground truth.
"""
from __future__ import annotations
import glob
import os
import re
import numpy as np

import config as C
from drift.features import cut_features, feature_names

ROOT = os.path.join(C.EXTERNAL_DATA_ROOT, "06_FEMTOBearingDataSet")
LEARNING_ROOT = os.path.join(ROOT, "Training_set", "Learning_set")
TEST_ROOT = os.path.join(ROOT, "Validation_Set", "Full_Test_Set")

# The roles are declared at trajectory level.  Test trajectories never enter
# model fitting, hyperparameter selection, or uncertainty calibration.
SOURCE_NAMES = ("B1_1", "B1_2", "B2_1", "B2_2", "B3_2")
VALIDATION_NAMES = ("B3_1",)
CALIBRATION_NAMES = ("B1_4", "B1_5", "B1_6", "B1_7",
                     "B2_4", "B2_5", "B2_6", "B2_7")
TARGET_NAMES = ("B1_3", "B2_3", "B3_3")
SPLITS = {
    "source": SOURCE_NAMES,
    "validation": VALIDATION_NAMES,
    "calibration": CALIBRATION_NAMES,
    "target": TARGET_NAMES,
}


def _directory(name):
    condition, replicate = (int(value) for value in name[1:].split("_"))
    root = LEARNING_ROOT if replicate <= 2 else TEST_ROOT
    return os.path.join(root, f"Bearing{condition}_{replicate}")


BEARINGS = {
    name: _directory(name)
    for names in SPLITS.values()
    for name in names
}
BASELINE_WINDOWS = 20
CACHE = os.path.join(C.CACHE_DIR, "femto_external_log_energy_v3_cache.npz")


def _number(path):
    match = re.search(r"acc_(\d+)\.csv$", path)
    return int(match.group(1)) if match else -1


def _read_acc(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        first = handle.readline()
    delimiter = ";" if ";" in first else ","
    arr = np.loadtxt(path, delimiter=delimiter, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Unexpected FEMTO acceleration file: {path} {arr.shape}")
    return arr[:, -2:]


def build_cache(force=False):
    if os.path.exists(CACHE) and not force:
        return
    store = {}
    for name, directory in BEARINGS.items():
        files = sorted(glob.glob(os.path.join(directory, "acc_*.csv")), key=_number)
        if not files:
            raise FileNotFoundError(f"No acceleration files in {directory}")
        signals, features, rms_trace = [], [], []
        for j, path in enumerate(files):
            acc = _read_acc(path)
            features.append(cut_features(acc, C.N_FREQ_BANDS))
            rms_trace.append(float(np.sqrt(np.mean(acc ** 2))))
            # FEMTO windows contain 2560 samples; adaptive contiguous pooling to 128.
            edges = np.linspace(0, len(acc), 129).astype(int)
            pooled = np.stack([acc[edges[i]:edges[i + 1]].mean(0)
                               for i in range(128)], axis=0)
            signals.append(pooled.astype(np.float32))
            if (j + 1) % 500 == 0:
                print(f"[femto-cache] {name}: {j + 1}/{len(files)}", flush=True)
        n = len(files)
        store[f"{name}_X"] = np.stack(features)
        store[f"{name}_S"] = np.stack(signals)
        # Dimensionless excess-energy exposure.  The baseline window count is a
        # fixed, predeclared protocol constant and cannot depend on the unknown
        # trajectory endpoint.
        rms_trace = np.asarray(rms_trace)
        baseline_n = BASELINE_WINDOWS
        if n < baseline_n:
            raise ValueError(f"{name} has only {n} windows; need {baseline_n}")
        energy = rms_trace ** 2
        baseline = float(np.median(energy[:baseline_n]) + 1e-12)
        increments = np.maximum(
            np.log(np.maximum(energy / baseline, 1e-12)), 0.0)
        increments[0] = 0.0
        exposure = np.cumsum(increments)
        if exposure[-1] <= 0:
            raise ValueError(f"No positive excess-energy exposure for {name}")
        # Keep the raw cumulative exposure. Dividing by a target endpoint would
        # use future information; experiments fit one state unit on sources.
        state = exposure
        store[f"{name}_W"] = state
        store[f"{name}_log_exposure_rate"] = increments
        store[f"{name}_baseline_energy"] = baseline
        store[f"{name}_baseline_windows"] = baseline_n
        store[f"{name}_rms"] = rms_trace
    store["protocol_version"] = "v3_fixed_prefix_log_energy_trajectory_split"
    store["baseline_windows"] = BASELINE_WINDOWS
    np.savez_compressed(CACHE, **store)
    print("[femto-cache] saved", CACHE, flush=True)


def get_femto_dataset(name):
    if name not in BEARINGS:
        raise KeyError(name)
    build_cache()
    data = np.load(CACHE)
    w = data[f"{name}_W"]
    delta = np.zeros_like(w); delta[1:] = np.diff(w)
    role = next(role for role, names in SPLITS.items() if name in names)
    return {"cond": name, "role": role,
            "X": data[f"{name}_X"], "S": data[f"{name}_S"],
            "W": w, "delta": delta, "W0": float(w[0]),
            "baseline_windows": int(data[f"{name}_baseline_windows"]),
            "signal_norm": "source_global",
            "stage": np.minimum((w / 34).astype(int), 2),
            "feature_names": feature_names(["Horizontal", "Vertical"],
                                           C.N_FREQ_BANDS)}
