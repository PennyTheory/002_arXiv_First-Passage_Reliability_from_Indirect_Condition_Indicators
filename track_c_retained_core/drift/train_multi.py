"""Segmented hierarchical training for independent monotone trajectories."""
from __future__ import annotations

import numpy as np
import torch

import config as C
from data.loaders import DomainScaler
from drift.losses import gaussian_nll, integrate_torch, smoothness
from drift.models.drift_net import DRIFTNet
from drift.train import _device, prepare_inputs, set_seed


def train_drift_multi(sources, *, variant="conv", epochs=None, lr=C.LR,
                      kl_weight=C.KL_WEIGHT, lambda_rate=C.LAMBDA_RATE,
                      lambda_traj=C.LAMBDA_TRAJ,
                      lambda_mono=C.LAMBDA_MONO, hierarchical_scale=True,
                      scale_regularization=0.05, ablation=None,
                      verbose=True, seed=C.SEED, path_weights=None):
    """Fit one shared rate map while resetting state on every source path."""
    if not sources:
        raise ValueError("At least one source trajectory is required")
    channels = {b["S"].shape[2] for b in sources}
    feature_dims = {b["X"].shape[1] for b in sources}
    if len(channels) != 1 or len(feature_dims) != 1:
        raise ValueError("All source paths must share signal and feature dimensions")

    set_seed(seed)
    dev = _device()
    epochs = epochs or C.EPOCHS
    scaler = DomainScaler().fit(np.concatenate([b["X"] for b in sources], axis=0))
    signal_stats = None
    if any(b.get("signal_norm", "per_window") == "source_global"
           for b in sources):
        if not all(b.get("signal_norm", "per_window") == "source_global"
                   for b in sources):
            raise ValueError("Mixed signal normalization modes in multi-source fit")
        raw_s = np.concatenate([
            np.transpose(b["S"].astype(np.float32), (0, 2, 1))
            for b in sources], axis=0)
        signal_stats = (raw_s.mean(axis=(0, 2), keepdims=True),
                        raw_s.std(axis=(0, 2), keepdims=True) + 1e-6)
        scaler.signal_stats_ = signal_stats
    tensors = []
    for bundle in sources:
        st, xt, _ = prepare_inputs(bundle, scaler=scaler, device=dev,
                                    signal_stats=signal_stats)
        tensors.append((st, xt,
                        torch.as_tensor(bundle["delta"], dtype=torch.float32,
                                        device=dev),
                        torch.as_tensor(bundle["W"], dtype=torch.float32,
                                        device=dev),
                        float(bundle["W"][0])))
    if path_weights is None:
        path_weights = np.ones(len(tensors), dtype=float)
    path_weights = np.asarray(path_weights, dtype=float)
    if len(path_weights) != len(tensors) or np.any(path_weights < 0):
        raise ValueError("path_weights must be non-negative and match sources")
    if path_weights.sum() <= 0:
        raise ValueError("path_weights must have positive sum")
    path_weights = path_weights / path_weights.sum()
    weight_t = torch.as_tensor(path_weights, dtype=torch.float32, device=dev)

    model = DRIFTNet(n_channels=next(iter(channels)),
                     feat_dim=next(iter(feature_dims)), variant=variant,
                     **(ablation or {})).to(dev)
    log_scales = torch.nn.Parameter(torch.zeros(len(sources), device=dev),
                                    requires_grad=hierarchical_scale)
    parameters = list(model.parameters())
    if hierarchical_scale:
        parameters.append(log_scales)
    optimizer = torch.optim.Adam(parameters, lr=lr)
    total_n = sum(len(b["W"]) for b in sources)
    history = {"epoch": [], "loss": [], "rate_nll": [], "traj_nll": [],
               "smoothness": [], "kl": [], "source_scales": []}

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        centred = log_scales - log_scales.mean() if hierarchical_scale else log_scales
        path_rate, path_traj, path_smooth = [], [], []
        for j, (signals, features, true_rate, true_state, w0) in enumerate(tensors):
            mean, std, _ = model(signals, features)
            scale = torch.exp(centred[j]) if hierarchical_scale else mean.new_tensor(1.0)
            mean, std = mean * scale, std * scale
            path_rate.append(gaussian_nll(true_rate, mean, std))
            pred_state, pred_var = integrate_torch(mean, std, w0)
            path_traj.append(gaussian_nll(true_state, pred_state,
                                          torch.sqrt(pred_var)))
            path_smooth.append(smoothness(mean))
        rate_nll = torch.sum(torch.stack(path_rate) * weight_t)
        traj_nll = torch.sum(torch.stack(path_traj) * weight_t)
        mono = torch.sum(torch.stack(path_smooth) * weight_t)
        kl = model.kl() / total_n
        beta = kl_weight * min(1.0, (epoch + 1) / max(1, C.KL_ANNEAL_EPOCHS))
        random_effect_penalty = (centred.square().mean()
                                 if hierarchical_scale else kl.new_zeros(()))
        loss = (lambda_rate * rate_nll + lambda_traj * traj_nll
                + lambda_mono * mono + beta * kl
                + scale_regularization * random_effect_penalty)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step()

        history["epoch"].append(epoch)
        history["loss"].append(float(loss.detach()))
        history["rate_nll"].append(float(rate_nll.detach()))
        history["traj_nll"].append(float(traj_nll.detach()))
        history["smoothness"].append(float(mono.detach()))
        history["kl"].append(float(kl.detach()))
        history["source_scales"].append(
            torch.exp(centred.detach()).cpu().numpy().tolist())
        if verbose and (epoch % 25 == 0 or epoch == epochs - 1):
            scales = ",".join(f"{v:.3f}" for v in history["source_scales"][-1])
            print(f"  ep{epoch:3d} loss={float(loss.detach()):.4f} "
                  f"rate={float(rate_nll.detach()):.4f} "
                  f"traj={float(traj_nll.detach()):.4f} "
                  f"scales=[{scales}]", flush=True)

    centred = log_scales.detach() - log_scales.detach().mean()
    model._source_scales = torch.exp(centred).cpu().numpy()
    model._source_names = [str(b.get("cond", j)) for j, b in enumerate(sources)]
    model._mode = "rate"
    return model, scaler, history
