"""
Data loading and caching for the PHM2010 milling benchmark (conditions c1/c4/c6).

Public API
----------
load_wear(cond)            -> (N,) max-flute wear (micrometres), monotone
load_signal(cond, i)       -> (T, 7) raw signal for cut i (1-based)
build_feature_cache()      -> compute & cache per-cut feature matrices
load_features()            -> dict{cond: (N, D)} raw features (+ names)
get_dataset(cond, ...)     -> features, wear, increments, stage labels

Notes
-----
* Wear target is the maximum of the three flute wear values (standard practice).
* Increment (rate) delta_n = W_n - W_{n-1}, with delta_0 := 0 and W_0 := W[0]
  treated as the known initial state of the state-space tracker.
* "stage" labels split each trajectory into run-in / steady / severe wear by
  wear-rate quantiles, used for the attention-interpretability analysis.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

import config as C
from drift.features import cut_features, feature_names


# --------------------------------------------------------------------------- #
# Raw loaders                                                                  #
# --------------------------------------------------------------------------- #
def load_wear(cond: str) -> np.ndarray:
    path = os.path.join(C.DATA_ROOT, cond, f"{cond}_wear.csv")
    df = pd.read_csv(path)
    wmax = df[["flute_1", "flute_2", "flute_3"]].max(axis=1).values.astype(np.float64)
    # enforce exact monotonicity (data already monotone; guards against tiny noise)
    return np.maximum.accumulate(wmax)


def _signal_path(cond: str, i: int) -> str:
    return os.path.join(C.DATA_ROOT, cond, cond, f"c_{cond[1:]}_{i:03d}.csv")


def load_signal(cond: str, i: int) -> np.ndarray:
    """Load raw (T, 7) signal for 1-based cut index i."""
    arr = pd.read_csv(_signal_path(cond, i), header=None).values
    return arr.astype(np.float32)


def downsample_signal(sig: np.ndarray, L: int = 1024) -> np.ndarray:
    """Mean-pool a (T, C) signal into (L, C) via contiguous bins (also denoises)."""
    T = sig.shape[0]
    idx = (np.arange(L) * T // L).astype(int)
    sums = np.add.reduceat(sig, idx, axis=0)             # (L, C)
    counts = np.diff(np.append(idx, T)).astype(np.float32)
    return (sums / counts[:, None]).astype(np.float32)


# --------------------------------------------------------------------------- #
# Feature cache                                                                #
# --------------------------------------------------------------------------- #
def build_feature_cache(force: bool = False, verbose: bool = True,
                        sig_len: int = 1024) -> None:
    if os.path.exists(C.FEATURE_CACHE) and not force:
        if verbose:
            print(f"[cache] exists: {C.FEATURE_CACHE}")
        return
    store = {}
    for cond in C.CONDITIONS:
        feats, sigs = [], []
        for i in range(1, C.N_CUTS + 1):
            sig = load_signal(cond, i)
            feats.append(cut_features(sig, C.N_FREQ_BANDS))
            sigs.append(downsample_signal(sig, sig_len))
            if verbose and i % 50 == 0:
                print(f"[cache] {cond} {i}/{C.N_CUTS}")
        store[f"{cond}_X"] = np.stack(feats, axis=0)          # (N, D)
        store[f"{cond}_S"] = np.stack(sigs, axis=0)           # (N, L, C)
        store[f"{cond}_W"] = load_wear(cond)                  # (N,)
        if verbose:
            print(f"[cache] {cond} done: X={store[f'{cond}_X'].shape} "
                  f"S={store[f'{cond}_S'].shape}")
    names = np.array(feature_names(C.CHANNEL_NAMES, C.N_FREQ_BANDS))
    np.savez_compressed(C.FEATURE_CACHE, feature_names=names, **store)
    if verbose:
        print(f"[cache] saved -> {C.FEATURE_CACHE}")


def load_features():
    if not os.path.exists(C.FEATURE_CACHE):
        build_feature_cache()
    z = np.load(C.FEATURE_CACHE, allow_pickle=True)
    X = {c: z[f"{c}_X"] for c in C.CONDITIONS}
    W = {c: z[f"{c}_W"] for c in C.CONDITIONS}
    names = list(z["feature_names"])
    return X, W, names


def load_signals():
    """Return dict{cond: (N, L, C)} downsampled signal windows."""
    if not os.path.exists(C.FEATURE_CACHE):
        build_feature_cache()
    z = np.load(C.FEATURE_CACHE, allow_pickle=True)
    return {c: z[f"{c}_S"] for c in C.CONDITIONS}


# --------------------------------------------------------------------------- #
# Derived quantities                                                          #
# --------------------------------------------------------------------------- #
def increments(W: np.ndarray) -> np.ndarray:
    """delta_n = W_n - W_{n-1}; delta[0] = 0."""
    d = np.zeros_like(W)
    d[1:] = np.diff(W)
    return np.clip(d, 0.0, None)


def stage_labels(W: np.ndarray) -> np.ndarray:
    """
    Split trajectory into 3 degradation stages by cumulative-wear thresholds
    (run-in / steady / severe): 0, 1, 2. Uses 1/3 and 2/3 of total wear span,
    a monotone-wear analogue of the classic three-stage wear curve.
    """
    lo, hi = W.min(), W.max()
    t1 = lo + (hi - lo) / 3.0
    t2 = lo + 2.0 * (hi - lo) / 3.0
    s = np.zeros_like(W, dtype=int)
    s[W > t1] = 1
    s[W > t2] = 2
    return s


class DomainScaler:
    """Per-feature robust standardization (median / IQR) fit on a source domain.

    Removes condition-specific offset & scale from *inputs* so the learned rate
    map is domain-invariant. IQR (robust) avoids sensitivity to signal outliers.
    """

    def __init__(self):
        self.med_ = None
        self.iqr_ = None

    def fit(self, X: np.ndarray) -> "DomainScaler":
        self.med_ = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        self.iqr_ = np.where((q75 - q25) < 1e-8, 1.0, (q75 - q25))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.med_) / self.iqr_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def get_dataset(cond: str):
    """Return a dict bundle for one condition."""
    X, W, names = load_features()
    S = load_signals()
    Wc = W[cond]
    return {
        "cond": cond,
        "X": X[cond],
        "S": S[cond],
        "W": Wc,
        "delta": increments(Wc),
        "stage": stage_labels(Wc),
        "feature_names": names,
        "W0": float(Wc[0]),
    }
