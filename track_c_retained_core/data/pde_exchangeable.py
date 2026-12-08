"""Frozen exchangeable PDE cohort for trajectory-level conformal validation."""
from __future__ import annotations

import os

import numpy as np

import config as C
from data.diffusion_reaction import CHANNELS, _profiles
from data.diffusion_reaction_parameter import simulate
from drift.features import cut_features, feature_names


N_CALIBRATION = 19
N_TARGET = 6
CACHE = os.path.join(C.CACHE_DIR, "pde_exchangeable_conformal_v1_cache.npz")

# Parameters and initial fields are iid draws from one declared distribution.
_rng = np.random.default_rng(20260721)
PARAMETERS = np.column_stack([
    _rng.uniform(0.0005, 0.0018, N_CALIBRATION + N_TARGET),
    _rng.uniform(0.0030, 0.0090, N_CALIBRATION + N_TARGET),
    _rng.uniform(0.0030, 0.0100, N_CALIBRATION + N_TARGET),
])
SEEDS = _rng.choice(np.arange(10000, 100000),
                    N_CALIBRATION + N_TARGET, replace=False)
CALIBRATION_NAMES = tuple(f"PDEC_C{i:02d}" for i in range(N_CALIBRATION))
TARGET_NAMES = tuple(f"PDEC_T{i:02d}" for i in range(N_TARGET))
NAMES = CALIBRATION_NAMES + TARGET_NAMES


def build_cache(force=False):
    if os.path.exists(CACHE) and not force:
        return
    store = {"protocol_version": "v1_iid_frozen_19cal_6target"}
    for index, name in enumerate(NAMES):
        du, dv, reaction = PARAMETERS[index]
        field, time = simulate(du, dv, reaction, int(SEEDS[index]))
        field, time = field[1:], time[1:]
        signal = _profiles(field)
        features = np.stack([cut_features(row, C.N_FREQ_BANDS)
                             for row in signal])
        change = np.diff(field.astype(np.float64), axis=0)
        rate = np.zeros(len(field), float)
        rate[1:] = np.sqrt(np.mean(change**2, axis=(1, 2, 3)))
        prefix = f"{name}_"
        store[prefix + "X"] = features
        store[prefix + "S"] = signal
        store[prefix + "W"] = np.cumsum(rate)
        store[prefix + "rate"] = rate
        store[prefix + "params"] = PARAMETERS[index]
        store[prefix + "seed"] = SEEDS[index]
        print(f"[pde-conformal] {name}", flush=True)
    np.savez_compressed(CACHE, **store)
    print("[pde-conformal] saved", CACHE, flush=True)


def get_exchangeable_dataset(name):
    if name not in NAMES:
        raise KeyError(name)
    build_cache()
    data = np.load(CACHE)
    prefix = f"{name}_"
    state = data[prefix + "W"]
    delta = np.zeros_like(state)
    delta[1:] = np.diff(state)
    index = NAMES.index(name)
    return {
        "cond": name,
        "role": "calibration" if name in CALIBRATION_NAMES else "target",
        "parameters": PARAMETERS[index].copy(), "seed": int(SEEDS[index]),
        "X": data[prefix + "X"], "S": data[prefix + "S"],
        "W": state, "delta": delta, "W0": float(state[0]),
        "signal_norm": "source_global",
        "stage": np.minimum((state / 34).astype(int), 2),
        "feature_names": feature_names(CHANNELS, C.N_FREQ_BANDS),
    }
