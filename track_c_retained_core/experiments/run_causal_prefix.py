"""Strict causal prefix-anchor benchmark across three trajectory families.

Only labels at t=0 and in an early prefix are used for target calibration. All
reported scores are computed on the untouched suffix after the last anchor.
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C
from data.loaders import get_dataset as get_phm
from data.femto import BEARINGS, SOURCE_NAMES, TARGET_NAMES, get_femto_dataset
from data.diffusion_reaction import TRAJECTORIES, get_diffusion_reaction_dataset
from drift import tracker
from drift.causal import (anchor_covariate_transport, causal_anchor_controls,
                          positive_rate_transport,
                          prefix_anchor_indices, scale_bundle,
                          source_unit_scale, suffix_mask)
from drift.domain_adaptation import fit_predict
from drift.metrics import mae, r2, rmse
from drift.train import prepare_inputs
from drift.train_multi import train_drift_multi


DEFAULT_SEEDS = list(range(41, 51))
PREFIXES = [0.05, 0.10, 0.20, 0.30, 0.40]


def _pool_sources(sources):
    """Pool independent labelled rows for non-sequential regression baselines."""
    first = sources[0]
    return {"cond": "pooled_sources",
            "X": np.concatenate([b["X"] for b in sources]),
            "S": np.concatenate([b["S"] for b in sources]),
            "W": np.concatenate([b["W"] for b in sources]),
            "delta": np.concatenate([b["delta"] for b in sources]),
            "W0": float(first["W"][0]),
            "feature_names": first.get("feature_names", [])}


def _metric(y, pred, mask):
    return {"R2": r2(y[mask], pred[mask]),
            "MAE": mae(y[mask], pred[mask]),
            "RMSE": rmse(y[mask], pred[mask])}


def _causal_rate(model, target, scaler, anchors, *, transport=False, seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = "cuda" if C.DEVICE == "cuda" else "cpu"
    s, x, _ = prepare_inputs(target, scaler=scaler, device=device)
    dm, ale, epi = model.predict_rate(s, x, n_samples=C.MC_SAMPLES)
    dm = np.maximum(np.asarray(dm, float), 0.0)
    dm[0] = 0.0
    var = np.maximum(np.asarray(ale, float) + np.asarray(epi, float), 1e-10)
    anchor_dict = {int(i): float(target["W"][i]) for i in anchors}
    if transport:
        moved, info = positive_rate_transport(
            dm, target["W"], anchors, float(target["W"][0]),
            coordinate="log_rate", n_basis=min(5, max(2, len(anchors))))
        ratio = moved / np.maximum(dm, 1e-8)
        var *= ratio ** 2
        dm = moved
    else:
        dm, scale = tracker.calibrate_rate_scale(
            dm, anchor_dict, float(target["W"][0]))
        var *= scale ** 2
    mean, _ = tracker.integrate(dm, var, float(target["W"][0]),
                                anchors=anchor_dict, meas_noise=1e-5)
    return mean


def _ridge_rate(source, target, anchors, transport):
    scaler = StandardScaler().fit(source["X"])
    model = Ridge(alpha=10.0).fit(scaler.transform(source["X"]), source["delta"])
    rate = np.maximum(model.predict(scaler.transform(target["X"])), 0.0)
    rate[0] = 0.0
    anchor_dict = {int(i): float(target["W"][i]) for i in anchors}
    if transport:
        rate, _ = positive_rate_transport(
            rate, target["W"], anchors, float(target["W"][0]),
            coordinate="log_rate", n_basis=min(5, max(2, len(anchors))))
    else:
        rate, scale = tracker.calibrate_rate_scale(
            rate, anchor_dict, float(target["W"][0]))
    mean, _ = tracker.integrate(rate, np.full(len(rate), 1e-8),
                                float(target["W"][0]), anchors=anchor_dict,
                                meas_noise=1e-5)
    return mean


def _ridge_raw_rate(source, target):
    scaler = StandardScaler().fit(source["X"])
    model = Ridge(alpha=10.0).fit(scaler.transform(source["X"]), source["delta"])
    rate = np.maximum(model.predict(scaler.transform(target["X"])), 0.0)
    rate[0] = 0.0
    return rate


def _affine_level(source, target, anchors, method, seed):
    pred = fit_predict(source, target, method=method, seed=seed, epochs=int(
                       os.environ.get("CAUSAL_DA_EPOCHS", "180")),
                       adapt_X=target["X"][:max(anchors) + 1])
    idx = np.asarray(anchors, int)
    if len(idx) < 2 or np.std(pred[idx]) < 1e-10:
        return np.full(len(pred), float(np.mean(target["W"][idx])))
    a, b = np.polyfit(pred[idx], target["W"][idx], 1)
    return a * pred + b


def _dataset_specs():
    phm = {c: get_phm(c) for c in C.CONDITIONS}
    femto = {n: get_femto_dataset(n) for n in BEARINGS}
    pde = {n: get_diffusion_reaction_dataset(n) for n in TRAJECTORIES}
    return {
        "PHM2010": ([phm["c1"], phm["c4"]], [phm["c6"]]),
        "FEMTO": ([femto[n] for n in SOURCE_NAMES],
                   [femto[n] for n in TARGET_NAMES]),
        "Diffusion-reaction": ([pde["DR_0000_source"], pde["DR_0001_val"]],
                                [pde[n] for n in pde if n.endswith("target")]),
    }


def main():
    seeds_text = os.environ.get("CAUSAL_SEEDS", ",".join(map(str, DEFAULT_SEEDS)))
    seeds = [int(x) for x in seeds_text.split(",") if x.strip()]
    epochs = int(os.environ.get("CAUSAL_EPOCHS", "180"))
    prefixes = [float(x) for x in os.environ.get(
        "CAUSAL_PREFIXES", ",".join(map(str, PREFIXES))).split(",")]
    rows = []
    primary_methods = {"PHM2010": "DRIFT-positive-transport",
                       "FEMTO": "Anchor-adaptive positive transport",
                       "Diffusion-reaction": "DRIFT-positive-transport"}
    da_prefixes = {float(x) for x in os.environ.get(
        "CAUSAL_DA_PREFIXES", "0.20").split(",") if x.strip()}
    for family, (raw_sources, raw_targets) in _dataset_specs().items():
        factor = 1.0 if family == "PHM2010" else source_unit_scale(raw_sources)
        sources = [scale_bundle(b, factor) for b in raw_sources]
        targets = [scale_bundle(b, factor) for b in raw_targets]
        pooled = _pool_sources(sources)
        print(f"[{family}] source_unit_factor={factor:.8g}", flush=True)
        for seed in seeds:
            print(f"[{family}] train seed={seed}", flush=True)
            model, scaler, _ = train_drift_multi(
                sources, epochs=epochs, seed=seed, verbose=False,
                hierarchical_scale=False,
                path_weights=([0.8, 0.2] if family == "PHM2010" else None))
            for target in targets:
                for fraction in prefixes:
                    anchors = prefix_anchor_indices(len(target["W"]), 12, fraction)
                    mask = suffix_mask(len(target["W"]), anchors)
                    if mask.sum() < 3:
                        continue
                    predictions = {
                        "DRIFT-global": _causal_rate(model, target, scaler,
                                                       anchors, transport=False,
                                                       seed=seed),
                        "DRIFT-positive-transport": _causal_rate(
                            model, target, scaler, anchors, transport=True,
                            seed=seed),
                        "Ridge-positive-transport": _ridge_rate(
                            pooled, target, anchors, transport=True),
                    }
                    # Fixed shrinkage (0.25) is selected on the held-out
                    # validation trajectory, then frozen before target scoring.
                    # It lets a few prefix intervals correct local covariate
                    # mismatch without allowing a high-variance target fit.
                    raw_dm = _ridge_raw_rate(pooled, target)
                    moved, _ = anchor_covariate_transport(
                        raw_dm, target["X"], target["W"], anchors,
                        float(target["W"][0]), blend=0.25)
                    moved_mean, _ = tracker.integrate(
                        moved, np.full(len(moved), 1e-8),
                        float(target["W"][0]),
                        anchors={i: float(target["W"][i]) for i in anchors},
                        meas_noise=1e-5)
                    predictions["Anchor-adaptive positive transport"] = moved_mean
                    controls = causal_anchor_controls(target["W"], anchors)
                    predictions.update(controls)
                    if any(abs(fraction - q) < 1e-8 for q in da_prefixes):
                        for da_method, label in [("source", "Source-MLP-prefix"),
                                                  ("coral", "Deep-CORAL-prefix"),
                                                  ("dann", "DANN-prefix")]:
                            predictions[label] = _affine_level(
                                pooled, target, anchors, da_method, seed)
                    for method, pred in predictions.items():
                        rec = {"family": family, "target": target["cond"],
                               "seed": seed, "prefix_fraction": fraction,
                               "n_anchor": len(anchors), "method": method,
                               "primary": method == primary_methods[family]}
                        rec.update(_metric(target["W"], np.asarray(pred), mask))
                        rows.append(rec)

    frame = pd.DataFrame(rows)
    summary = (frame.groupby(["family", "prefix_fraction", "method"])
               .agg(n=("R2", "size"), R2_mean=("R2", "mean"),
                    R2_sd=("R2", "std"), MAE_mean=("MAE", "mean"),
                    RMSE_mean=("RMSE", "mean"))
               .reset_index())
    primary_frame = frame[frame["primary"]].copy()
    primary_summary = (primary_frame.groupby(
        ["family", "prefix_fraction", "method"])
        .agg(n=("R2", "size"), R2_mean=("R2", "mean"),
             R2_sd=("R2", "std"), MAE_mean=("MAE", "mean"),
             RMSE_mean=("RMSE", "mean")).reset_index())
    out = os.path.join(C.TAB_DIR, "T14_causal_prefix_multiseed.xlsx")
    with pd.ExcelWriter(out) as writer:
        frame.to_excel(writer, sheet_name="per_seed_target", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)
        primary_frame.to_excel(writer, sheet_name="primary_per_seed", index=False)
        primary_summary.to_excel(writer, sheet_name="primary_summary", index=False)
    print(summary.to_string(index=False), flush=True)
    print("saved:", out, flush=True)


if __name__ == "__main__":
    main()
