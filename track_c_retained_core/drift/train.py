"""
DRIFT-Net training and inference orchestration.

Full-batch optimization (N=315 cuts fits trivially on-GPU). Trains the Bayesian
rate network with a combined rate + trajectory ELBO objective, then exposes a
`predict_trajectory` routine that runs the state-space tracker (initial-state-only
or with k target anchors) and returns a calibrated state trajectory and intervals.
"""
from __future__ import annotations
import numpy as np
import torch

import config as C
from data.loaders import DomainScaler
from drift.models.drift_net import DRIFTNet
from drift.losses import gaussian_nll, integrate_torch, smoothness
from drift.metrics import r2
from drift import tracker


def set_seed(seed=C.SEED):
    np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device():
    return "cuda" if (C.DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"


def prepare_inputs(bundle, scaler=None, fit=False, device=None,
                   signal_stats=None):
    """Normalise inputs. Signals: per-cut per-channel z-score (domain-invariant
    shape). Physics features: robust DomainScaler fit on the source domain."""
    device = device or _device()
    S = bundle["S"].astype(np.float32)                      # (N, L, C)
    S = np.transpose(S, (0, 2, 1))                          # (N, C, L)
    signal_mode = bundle.get("signal_norm", "per_window")
    if signal_mode == "source_global":
        if signal_stats is None and scaler is not None:
            signal_stats = getattr(scaler, "signal_stats_", None)
        if signal_stats is None:
            raise ValueError("source_global normalization requires source stats")
        mu, sd = signal_stats
        S = (S - mu) / np.maximum(sd, 1e-6)
    elif signal_mode == "raw":
        pass
    else:
        mu = S.mean(axis=2, keepdims=True)
        sd = S.std(axis=2, keepdims=True) + 1e-6
        S = (S - mu) / sd
    X = bundle["X"].astype(np.float32)
    if fit or scaler is None:
        scaler = DomainScaler().fit(X)
    Xn = scaler.transform(X).astype(np.float32)
    St = torch.tensor(S, device=device)
    Xt = torch.tensor(Xn, device=device)
    return St, Xt, scaler


def train_drift(source, val=None, *, variant="conv", epochs=None,
                lr=C.LR, kl_weight=C.KL_WEIGHT, lambda_rate=C.LAMBDA_RATE,
                lambda_traj=C.LAMBDA_TRAJ, lambda_mono=C.LAMBDA_MONO,
                ablation=None, mode="rate", verbose=True, seed=C.SEED):
    """Train DRIFT-Net on a single source condition.

    mode='rate'  : predict per-cut increment, integrate to level (DRIFT-Net).
    mode='level' : predict the wear level directly (deep/Bayesian baseline &
                   the headline rate-vs-level ablation).

    `ablation` dict may set: use_multiscale, use_channel_attn,
    use_temporal_attn, use_bayes_head, use_physics (all default True).
    """
    set_seed(seed)
    device = _device()
    epochs = epochs or C.EPOCHS
    ablation = ablation or {}

    signal_stats = None
    if source.get("signal_norm", "per_window") == "source_global":
        raw_s = np.transpose(source["S"].astype(np.float32), (0, 2, 1))
        signal_stats = (raw_s.mean(axis=(0, 2), keepdims=True),
                        raw_s.std(axis=(0, 2), keepdims=True) + 1e-6)
    St, Xt, scaler = prepare_inputs(source, fit=True, device=device,
                                    signal_stats=signal_stats)
    if signal_stats is not None:
        scaler.signal_stats_ = signal_stats
    delta = torch.tensor(source["delta"].astype(np.float32), device=device)
    Wtrue = torch.tensor(source["W"].astype(np.float32), device=device)
    W0 = float(source["W"][0])

    # Infer the sensor count from the bundle so the same training path can be
    # reused for external multi-sensor datasets (PHM2010 has 7 channels; FEMTO
    # bearing windows used in the external audit have 2).
    model = DRIFTNet(n_channels=source["S"].shape[2], feat_dim=Xt.shape[1],
                     variant=variant, **ablation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = St.shape[0]

    hist = {"epoch": [], "loss": [], "rate_nll": [], "traj_nll": [],
            "kl": [], "val_r2": []}
    if val is not None:
        Sv, Xv, _ = prepare_inputs(val, scaler=scaler, device=device)

    best_state, best_val = None, -1e9
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        mu, sigma, _ = model(St, Xt)
        if mode == "level":
            r_nll = gaussian_nll(Wtrue, mu, sigma)
            t_nll = r_nll
            mono = mu.new_zeros(())
        else:
            r_nll = gaussian_nll(delta, mu, sigma)
            pred_W, pred_var = integrate_torch(mu, sigma, W0)
            t_nll = gaussian_nll(Wtrue, pred_W, torch.sqrt(pred_var))
            mono = smoothness(mu)
        kl = model.kl() / N
        beta = kl_weight * min(1.0, (ep + 1) / max(1, C.KL_ANNEAL_EPOCHS))
        loss = lambda_rate * r_nll + lambda_traj * t_nll + lambda_mono * mono + beta * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        val_r2 = np.nan
        if val is not None and (ep % 5 == 0 or ep == epochs - 1):
            val_r2 = _quick_val_r2(model, Sv, Xv, val, mode=mode)
            if val_r2 > best_val:
                best_val = val_r2
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
        loss_f = float(loss.detach()); r_f = float(r_nll.detach())
        t_f = float(t_nll.detach()); kl_f = float(kl.detach())
        hist["epoch"].append(ep); hist["loss"].append(loss_f)
        hist["rate_nll"].append(r_f); hist["traj_nll"].append(t_f)
        hist["kl"].append(kl_f); hist["val_r2"].append(float(val_r2))
        if verbose and (ep % 25 == 0 or ep == epochs - 1):
            print(f"  ep{ep:3d} loss={loss_f:.4f} rate={r_f:.4f} "
                  f"traj={t_f:.4f} kl={kl_f:.2f} val_r2={val_r2:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model._mode = mode
    return model, scaler, hist


@torch.no_grad()
def _quick_val_r2(model, Sv, Xv, val, n_samples=10, mode="rate"):
    dm, av, ev = model.predict_rate(Sv, Xv, n_samples=n_samples)
    if mode == "level":
        return r2(val["W"], dm)
    m, _ = tracker.integrate(dm, av + ev, float(val["W"][0]))
    return r2(val["W"], m)


def predict_trajectory(model, bundle, scaler, *, n_samples=C.MC_SAMPLES,
                       anchors_k=0, anchor_strategy="stratified",
                       meas_noise=C.MEAS_NOISE_STD, calibrate_scale=True,
                       seed=C.SEED):
    """Run the tracker on a target condition; returns trajectory + CI.

    ``anchors_k=0`` means no *additional* target anchors.  The target initial
    state ``bundle["W"][0]`` is still used as the state initialization and must
    therefore be counted as one initial-state measurement in any label budget.
    """
    device = _device()
    St, Xt, _ = prepare_inputs(bundle, scaler=scaler, device=device)
    dm, av, ev = model.predict_rate(St, Xt, n_samples=n_samples)
    dvar = av + ev
    W0 = float(bundle["W"][0])
    anchors = {}
    scale = 1.0
    if anchors_k and anchors_k > 0:
        idx = tracker.select_anchors(dm, W0, anchors_k, anchor_strategy, seed)
        anchors = {i: float(bundle["W"][i]) for i in idx}
        if calibrate_scale:
            dm, scale = tracker.calibrate_rate_scale(dm, anchors, W0)
            dvar = dvar * (scale ** 2)
    m, P = tracker.integrate(dm, dvar, W0, anchors=anchors, meas_noise=meas_noise)
    sig = np.sqrt(P)
    return {
        "W_true": bundle["W"], "W_pred": m, "W_std": sig,
        "lo": m - 1.96 * sig, "hi": m + 1.96 * sig,
        "delta_mean": dm, "ale_var": av, "epi_var": ev,
        "anchors": anchors, "scale": scale,
    }


def predict_level(model, bundle, scaler, *, n_samples=C.MC_SAMPLES,
                  anchors_k=0, anchor_strategy="stratified", seed=C.SEED):
    """Direct-level baseline prediction with optional anchor AFFINE calibration.

    Affine calibration is provably the best a level-regressor can do on a rank-
    consistent target (its R2 ceiling is Pearson^2, cf. Theorem 1) -> the fair
    upper bound for level baselines to contrast against DRIFT-Net.
    """
    device = _device()
    St, Xt, _ = prepare_inputs(bundle, scaler=scaler, device=device)
    mc, ale, epi = model.predict_rate(St, Xt, n_samples=n_samples)  # mc=level here
    Wp = mc.copy()
    sig = np.sqrt(ale + epi)
    W_true = bundle["W"]
    if anchors_k and anchors_k > 0:
        idx = tracker.select_anchors(np.diff(Wp, prepend=Wp[0]),
                                     float(Wp[0]), anchors_k, anchor_strategy, seed)
        if len(idx) >= 2 and np.std(Wp[idx]) > 1e-6:
            a, b = np.polyfit(Wp[idx], W_true[idx], 1)   # affine fit on anchors
            a = float(np.clip(a, -20.0, 20.0))
            Wp = a * Wp + b
            sig = np.abs(a) * sig
    return {"W_true": W_true, "W_pred": Wp, "W_std": sig,
            "lo": Wp - 1.96 * sig, "hi": Wp + 1.96 * sig}
