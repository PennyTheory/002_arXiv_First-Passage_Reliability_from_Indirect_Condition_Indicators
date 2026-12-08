"""
DRIFT-Net global configuration.

Central place for data paths, feature spec, model & training hyperparameters,
and the cross-condition experimental protocol.

Paradigm: degradation RATE is domain-transferable (intensive); LEVEL is not
(extensive). We learn a Bayesian monotone rate delta = softplus(f_theta(x)) >= 0,
integrate to level W = W0 + sum(delta), and fuse minimal target anchors as
measurements inside a Bayesian state-space predict-update filter.
"""
from __future__ import annotations
import os

# --------------------------------------------------------------------------- #
# Data location (repository-relative; override with environment variables)    #
# --------------------------------------------------------------------------- #
_HERE = os.path.dirname(os.path.abspath(__file__))
EXTERNAL_DATA_ROOT = os.environ.get(
    "DRIFT_DATA_ROOT", os.path.join(_HERE, "external_data"))
# PHM2010 milling data (folders c1, c4, c6).
DATA_ROOT = os.environ.get(
    "PHM2010_ROOT", os.path.join(EXTERNAL_DATA_ROOT, "phm2010"))

CONDITIONS = ["c1", "c4", "c6"]          # three operating conditions
N_CUTS = 315                              # cuts per condition
N_CHANNELS = 7                            # Fx Fy Fz Vx Vy Vz AE
CHANNEL_NAMES = ["Force_X", "Force_Y", "Force_Z",
                 "Vib_X", "Vib_Y", "Vib_Z", "AE_RMS"]

# --------------------------------------------------------------------------- #
# Output directories                                                           #
# --------------------------------------------------------------------------- #
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.environ.get("DRIFT_RESULTS_DIR", os.path.join(PKG_DIR, "results"))
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
CACHE_DIR = os.path.join(RESULTS_DIR, "cache")
for _d in (RESULTS_DIR, FIG_DIR, TAB_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

FEATURE_CACHE = os.path.join(CACHE_DIR, "feature_cache.npz")

# --------------------------------------------------------------------------- #
# Feature frontend spec                                                        #
# --------------------------------------------------------------------------- #
# Number of frequency bands used for spectral-energy features (per channel).
N_FREQ_BANDS = 4
# Sampling rate is not documented for PHM2010; we use normalised-frequency
# bands, so absolute Hz is irrelevant. FFT bands are fractions of Nyquist.

# --------------------------------------------------------------------------- #
# Model hyperparameters (DRIFT-Net)                                            #
# --------------------------------------------------------------------------- #
MULTISCALE_KERNELS = [3, 6, 12, 24, 48, 96, 192]  # temporal scales
CONV_CHANNELS = 16                 # output channels per scale branch
POOL_LEN = 128                     # temporal length after backbone (attention cost)
ATTN_REDUCTION = 4                 # channel-attention bottleneck reduction
HIDDEN_DIMS = [64, 32, 16, 8]      # pyramid FC head
DROPOUT = 0.3
PRIOR_SIGMA = 1.0                  # weight prior N(0, PRIOR_SIGMA^2)
SIGMA_FLOOR = 1e-3                 # numerical floor on predicted std

# --------------------------------------------------------------------------- #
# Training                                                                      #
# --------------------------------------------------------------------------- #
SEED = 42
EPOCHS = 300
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 0.0
KL_WEIGHT = 1e-3                   # base KL scale (annealed)
KL_ANNEAL_EPOCHS = 100
LAMBDA_RATE = 1.0                  # per-cut rate NLL weight
LAMBDA_TRAJ = 1.0                  # trajectory NLL weight
LAMBDA_MONO = 0.1                  # monotonicity / smoothness weight
LAMBDA_ADV = 0.0                   # domain-adversarial weight (0 = off by default)
MC_SAMPLES = 30                    # Monte-Carlo forward passes at inference
DEVICE = "cuda"                    # falls back to cpu in code if unavailable

# --------------------------------------------------------------------------- #
# State-space tracker                                                          #
# --------------------------------------------------------------------------- #
MEAS_NOISE_STD = 2.0               # anchor measurement noise r (micrometres)
ANCHOR_COUNTS = [0, 1, 3, 6, 12, 24]   # few-shot anchor sweep

# --------------------------------------------------------------------------- #
# Cross-condition protocol                                                     #
# --------------------------------------------------------------------------- #
PRIMARY = {"train": "c1", "val": "c4", "test": "c6"}
TRANSFER_PAIRS = [(s, t) for s in CONDITIONS for t in CONDITIONS if s != t]

# Quick-mode toggle for self-testing (overridden by env DRIFT_QUICK=1)
QUICK = os.environ.get("DRIFT_QUICK", "0") == "1"
if QUICK:
    EPOCHS = 8
    MC_SAMPLES = 5
