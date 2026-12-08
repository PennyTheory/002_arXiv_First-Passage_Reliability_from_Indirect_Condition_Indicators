"""Reaction-diffusion external monotone-state benchmark loader.

Each HDF5 group is an independent simulated trajectory. The inferred state is
normalized cumulative field activity: the time integral of the spatial RMS
change of both state fields. This quantity is nondecreasing by construction and
retains a direct dynamical interpretation; it is not presented as a hidden
physical ground truth.
"""
from __future__ import annotations

import os
import h5py
import numpy as np

import config as C
from drift.features import cut_features, feature_names


PATH = os.path.join(C.EXTERNAL_DATA_ROOT,
                    "03_diffusion_reaction", "2D_diff-react_NA_NA.h5")
TRAJECTORIES = {
    "DR_0000_source": "0000",
    "DR_0001_val": "0001",
    "DR_0002_target": "0002",
    "DR_0003_target": "0003",
    "DR_0004_target": "0004",
}
CACHE = os.path.join(C.CACHE_DIR, "diffusion_reaction_activity_raw_v2_cache.npz")
CHANNELS = ["u_x_profile", "u_y_profile", "v_x_profile", "v_y_profile"]


def _profiles(field):
    """Compress (time, x, y, species) fields into four spatial profiles."""
    return np.stack([
        field[..., 0].mean(axis=2),
        field[..., 0].mean(axis=1),
        field[..., 1].mean(axis=2),
        field[..., 1].mean(axis=1),
    ], axis=-1).astype(np.float32)


def build_cache(force=False):
    if os.path.exists(CACHE) and not force:
        return
    if not os.path.exists(PATH):
        raise FileNotFoundError(PATH)
    store = {}
    with h5py.File(PATH, "r") as handle:
        for name, group_id in TRAJECTORIES.items():
            field = np.asarray(handle[group_id]["data"], dtype=np.float32)
            time = np.asarray(handle[group_id]["grid"]["t"], dtype=np.float64)
            # The t=0 -> 0.05 solver-initialization transient accounts for about
            # 81% of total path length in every audited realization. Define the
            # benchmark on the post-initialization dynamics starting at t=0.05.
            field = field[1:]
            time = time[1:]
            signal = _profiles(field)
            features = np.stack([cut_features(s, C.N_FREQ_BANDS)
                                 for s in signal])

            # Spatial L2 path length per time step, integrated in its raw unit.
            diff = np.diff(field.astype(np.float64), axis=0)
            rate = np.zeros(len(field), dtype=np.float64)
            rate[1:] = np.sqrt(np.mean(diff ** 2, axis=(1, 2, 3)))
            activity = np.cumsum(rate)
            if activity[-1] <= 0:
                raise ValueError(f"Zero field activity for {group_id}")
            # Never use the target endpoint to define its own state unit.
            state = activity

            store[f"{name}_X"] = features
            store[f"{name}_S"] = signal
            store[f"{name}_W"] = state
            store[f"{name}_time"] = time
            store[f"{name}_raw_rate"] = rate
    np.savez_compressed(CACHE, **store)
    print("[diffusion-reaction-cache] saved", CACHE, flush=True)


def get_diffusion_reaction_dataset(name):
    if name not in TRAJECTORIES:
        raise KeyError(name)
    build_cache()
    data = np.load(CACHE)
    state = data[f"{name}_W"]
    delta = np.zeros_like(state)
    delta[1:] = np.diff(state)
    return {
        "cond": name,
        "X": data[f"{name}_X"],
        "S": data[f"{name}_S"],
        "signal_norm": "source_global",
        "W": state,
        "delta": delta,
        "W0": float(state[0]),
        "stage": np.minimum((state / 34).astype(int), 2),
        "feature_names": feature_names(CHANNELS, C.N_FREQ_BANDS),
    }
