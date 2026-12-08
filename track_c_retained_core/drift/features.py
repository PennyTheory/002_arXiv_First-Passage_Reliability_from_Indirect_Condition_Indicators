"""
Physics-informed feature frontend.

Each raw cut is a (T, 7) multi-sensor signal (T ~ 1.3e5 samples). We compress it
into a compact, *intensive* feature vector whose statistics are comparable across
operating conditions (the basis of rate transferability). Features are grouped as:

  time-domain  : mean, std, rms, abs_mean, peak, peak2peak, kurtosis, skew,
                 crest_factor, energy                              (10 / channel)
  freq-domain  : spectral_centroid + N_FREQ_BANDS band-energy ratios
                                                                   (1+B / channel)

For 7 channels and B=4 bands: 7 * (10 + 1 + 4) = 105 features per cut.
"""
from __future__ import annotations
import numpy as np

_EPS = 1e-12
TIME_FEATS = ["mean", "std", "rms", "abs_mean", "peak", "p2p",
              "kurtosis", "skew", "crest", "energy"]


def _time_domain(x: np.ndarray) -> np.ndarray:
    """x: (T, C) -> (C, 10) time-domain features."""
    mean = x.mean(0)
    std = x.std(0)
    rms = np.sqrt((x ** 2).mean(0))
    abs_mean = np.abs(x).mean(0)
    peak = np.abs(x).max(0)
    p2p = x.max(0) - x.min(0)
    xc = x - mean
    var = (xc ** 2).mean(0) + _EPS
    kurt = (xc ** 4).mean(0) / var ** 2 - 3.0
    skew = (xc ** 3).mean(0) / var ** 1.5
    crest = peak / (rms + _EPS)
    energy = (x ** 2).mean(0)
    return np.stack([mean, std, rms, abs_mean, peak, p2p,
                     kurt, skew, crest, energy], axis=1)  # (C,10)


def _freq_domain(x: np.ndarray, n_bands: int) -> np.ndarray:
    """x: (T, C) -> (C, 1+n_bands): spectral centroid + band-energy ratios."""
    T = x.shape[0]
    xc = x - x.mean(0)
    spec = np.abs(np.fft.rfft(xc, axis=0)) ** 2      # (F, C) power spectrum
    F = spec.shape[0]
    freqs = np.linspace(0.0, 1.0, F)                 # normalised [0, Nyquist]
    total = spec.sum(0) + _EPS
    centroid = (spec * freqs[:, None]).sum(0) / total
    edges = np.linspace(0, F, n_bands + 1).astype(int)
    bands = []
    for i in range(n_bands):
        lo, hi = edges[i], edges[i + 1]
        bands.append(spec[lo:hi].sum(0) / total)     # energy fraction in band
    bands = np.stack(bands, axis=1)                  # (C, n_bands)
    return np.concatenate([centroid[:, None], bands], axis=1)  # (C, 1+n_bands)


def cut_features(signal: np.ndarray, n_bands: int = 4) -> np.ndarray:
    """
    Compute the flat feature vector for one cut.

    Parameters
    ----------
    signal : (T, C) float array
    n_bands : number of spectral bands

    Returns
    -------
    (C * (10 + 1 + n_bands),) float32 vector.
    """
    td = _time_domain(signal)                 # (C,10)
    fd = _freq_domain(signal, n_bands)        # (C,1+n_bands)
    feat = np.concatenate([td, fd], axis=1)   # (C, 15)
    return feat.reshape(-1).astype(np.float32)


def feature_names(channel_names, n_bands: int = 4):
    names = []
    band = ["centroid"] + [f"band{i+1}" for i in range(n_bands)]
    for ch in channel_names:
        for f in TIME_FEATS:
            names.append(f"{ch}:{f}")
        for f in band:
            names.append(f"{ch}:{f}")
    return names
