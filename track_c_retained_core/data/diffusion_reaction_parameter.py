"""Predeclared cross-parameter reaction-diffusion benchmark.

The equations and finite-volume/RK45 implementation follow PDEBench's MIT-
licensed ``sim_diff_react.py`` generator (Praditia et al., 2022).  This module
uses a smaller fixed spatial grid to make the full parameter protocol locally
reproducible; it does not reuse target endpoints in preprocessing.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags

import config as C
from data.diffusion_reaction import CHANNELS, _profiles
from drift.features import cut_features, feature_names


GRID_SIZE = 32
TIME_POINTS = 101
FINAL_TIME = 5.0
CACHE = os.path.join(
    C.CACHE_DIR, "diffusion_reaction_cross_parameter_v1_cache.npz")

# Source parameters occupy the box Du=[0.8,1.2]e-3, Dv=[4,6]e-3,
# k=[4,6]e-3.  "Interpolation" is inside that box; "extrapolation" is
# outside it in at least one coordinate.  Seeds are unique across all roles.
TRAJECTORIES = {
    "DRP_S0": ("source", "source", 0.0008, 0.0040, 0.0040, 100),
    "DRP_S1": ("source", "source", 0.0008, 0.0060, 0.0060, 101),
    "DRP_S2": ("source", "source", 0.0012, 0.0040, 0.0060, 102),
    "DRP_S3": ("source", "source", 0.0012, 0.0060, 0.0040, 103),
    "DRP_S4": ("source", "source", 0.0010, 0.0050, 0.0050, 104),
    "DRP_V0": ("validation", "interpolation", 0.0009, 0.0045, 0.0045, 200),
    "DRP_V1": ("validation", "interpolation", 0.0011, 0.0055, 0.0055, 201),
    "DRP_C0": ("calibration", "interpolation", 0.0009, 0.0055, 0.0050, 300),
    "DRP_C1": ("calibration", "interpolation", 0.0011, 0.0045, 0.0050, 301),
    "DRP_C2": ("calibration", "extrapolation", 0.0006, 0.0035, 0.0035, 302),
    "DRP_C3": ("calibration", "extrapolation", 0.0014, 0.0070, 0.0070, 303),
    "DRP_C4": ("calibration", "extrapolation", 0.0007, 0.0065, 0.0065, 304),
    "DRP_C5": ("calibration", "extrapolation", 0.0013, 0.0035, 0.0035, 305),
    "DRP_T0": ("target", "interpolation", 0.0009, 0.0050, 0.0055, 400),
    "DRP_T1": ("target", "interpolation", 0.0011, 0.0050, 0.0045, 401),
    "DRP_T2": ("target", "interpolation", 0.0010, 0.0045, 0.0055, 402),
    "DRP_T3": ("target", "extrapolation", 0.0005, 0.0030, 0.0030, 403),
    "DRP_T4": ("target", "extrapolation", 0.0015, 0.0075, 0.0075, 404),
    "DRP_T5": ("target", "extrapolation", 0.0018, 0.0090, 0.0100, 405),
}


def names_for(role):
    return tuple(name for name, values in TRAJECTORIES.items()
                 if values[0] == role)


def _laplacian(nx, ny, dx, dy):
    main = -2 * np.ones(nx) / dx**2 - 2 * np.ones(nx) / dy**2
    main[0] = main[-1] = -1 / dx**2 - 2 / dy**2
    main = np.tile(main, ny)
    main[:nx] = main[nx * (ny - 1):] = -2 / dx**2 - 1 / dy**2
    main[[0, nx - 1, nx * (ny - 1), nx * ny - 1]] = (
        -1 / dx**2 - 1 / dy**2)
    left = np.tile(np.r_[0.0, np.ones(nx - 1)], ny)[1:] / dx**2
    right = np.tile(np.r_[np.ones(nx - 1), 0.0], ny)[:-1] / dx**2
    vertical = np.ones(nx * (ny - 1)) / dy**2
    return diags([main, left, right, vertical, vertical],
                 [0, -1, 1, -nx, nx])


def simulate(du, dv, reaction, seed):
    """Run the official PDEBench dynamics with predeclared parameters."""
    nx = ny = GRID_SIZE
    dx = dy = 2.0 / GRID_SIZE
    lap = _laplacian(nx, ny, dx, dy)
    rng = np.random.default_rng(int(seed))
    initial = np.r_[rng.standard_normal(nx * ny),
                    rng.standard_normal(nx * ny)]

    def rhs(_, state):
        u, v = np.split(state, 2)
        du_dt = u - u**3 - reaction - v + du * (lap @ u)
        dv_dt = u - v + dv * (lap @ v)
        return np.r_[du_dt, dv_dt]

    time = np.linspace(0.0, FINAL_TIME, TIME_POINTS)
    solution = solve_ivp(rhs, (0.0, FINAL_TIME), initial, t_eval=time)
    if not solution.success:
        raise RuntimeError(solution.message)
    u, v = np.split(solution.y.T, 2, axis=1)
    return np.stack([u.reshape(-1, ny, nx), v.reshape(-1, ny, nx)], axis=-1), time


def build_cache(force=False):
    if os.path.exists(CACHE) and not force:
        return
    store = {
        "protocol_version": "v1_predeclared_cross_parameter",
        "grid_size": GRID_SIZE,
        "time_points": TIME_POINTS,
    }
    for name, (role, regime, du, dv, reaction, seed) in TRAJECTORIES.items():
        field, time = simulate(du, dv, reaction, seed)
        # Match the archived benchmark definition by excluding the initialization
        # transition from t=0 to t=0.05.
        field, time = field[1:], time[1:]
        signal = _profiles(field)
        features = np.stack([cut_features(row, C.N_FREQ_BANDS)
                             for row in signal])
        changes = np.diff(field.astype(np.float64), axis=0)
        rate = np.zeros(len(field), dtype=np.float64)
        rate[1:] = np.sqrt(np.mean(changes**2, axis=(1, 2, 3)))
        state = np.cumsum(rate)
        prefix = f"{name}_"
        store[prefix + "X"] = features
        store[prefix + "S"] = signal
        store[prefix + "W"] = state
        store[prefix + "time"] = time
        store[prefix + "raw_rate"] = rate
        store[prefix + "params"] = np.asarray([du, dv, reaction], float)
        store[prefix + "seed"] = int(seed)
        store[prefix + "role"] = role
        store[prefix + "regime"] = regime
        print(f"[cross-parameter-cache] {name}: {role}/{regime}", flush=True)
    np.savez_compressed(CACHE, **store)
    print("[cross-parameter-cache] saved", CACHE, flush=True)


def get_parameter_dataset(name):
    if name not in TRAJECTORIES:
        raise KeyError(name)
    build_cache()
    data = np.load(CACHE)
    prefix = f"{name}_"
    state = data[prefix + "W"]
    delta = np.zeros_like(state)
    delta[1:] = np.diff(state)
    role, regime, du, dv, reaction, seed = TRAJECTORIES[name]
    return {
        "cond": name, "role": role, "regime": regime,
        "parameters": {"Du": du, "Dv": dv, "k": reaction}, "seed": seed,
        "X": data[prefix + "X"], "S": data[prefix + "S"],
        "W": state, "delta": delta, "W0": float(state[0]),
        "signal_norm": "source_global",
        "stage": np.minimum((state / 34).astype(int), 2),
        "feature_names": feature_names(CHANNELS, C.N_FREQ_BANDS),
    }
