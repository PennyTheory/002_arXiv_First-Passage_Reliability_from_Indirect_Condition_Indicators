from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr
from scipy.stats import norm


def km(cells, confidence):
    times = sorted({c["event_cycle"] if c["event_observed"] else c["censor_cycle"] for c in cells})
    survival, greenwood = 1.0, 0.0
    z = float(norm.ppf((1.0 + confidence) / 2.0))
    out = []
    for time in times:
        at_risk = sum(
            (c["event_observed"] and c["event_cycle"] >= time)
            or ((not c["event_observed"]) and c["censor_cycle"] >= time)
            for c in cells
        )
        events = sum(c["event_observed"] and c["event_cycle"] == time for c in cells)
        if events:
            survival *= 1.0 - events / at_risk
            if at_risk > events:
                greenwood += events / (at_risk * (at_risk - events))
        if survival <= 0 or survival >= 1 or greenwood == 0:
            lower = upper = 0.0 if survival <= 0 else 1.0
        else:
            theta = math.log(-math.log(survival))
            se = math.sqrt(greenwood) / abs(math.log(survival))
            lower = math.exp(-math.exp(theta + z * se))
            upper = math.exp(-math.exp(theta - z * se))
        out.append((time, at_risk, events, survival, lower, upper))
    return out


def wiener_survival(params, condition, horizon, threshold_distance, scale):
    mu = params[f"mu[{condition}]"]
    sigma = params["sigma"]
    beta = params["beta"]
    lam = max(horizon / scale, 1e-12) ** beta
    root = sigma * math.sqrt(lam)
    first = float(log_ndtr((mu * lam - threshold_distance) / root))
    second = 2 * mu * threshold_distance / (sigma * sigma) + float(log_ndtr((-mu * lam - threshold_distance) / root))
    return max(0.0, min(1.0, 1 - math.exp(float(np.logaddexp(first, second)))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--registry", required=True)
    args = parser.parse_args()
    registry = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    values = {key: spec["value"] for key, spec in registry["parameters"].items()}
    rows = [json.loads(line) for line in (Path(args.results) / "raw_rows.jsonl").open(encoding="utf-8")]
    cells = [row for row in rows if row["experiment"] == "E2" and row["scenario"] == "CELL_EVENT"]
    curves = [row for row in rows if row["experiment"] == "E2" and row["scenario"] == "KM_CURVE"]
    wiener = [row for row in rows if row["experiment"] == "E3"]
    cell_ids = [row["physical_unit"] for row in cells]
    errors = {"duplicate_cells": len(cell_ids) - len(set(cell_ids)), "role_rule_violations": 0, "km_max_error": 0.0, "wiener_max_error": 0.0, "input_hash_missing": 0}
    for row in cells:
        expected = "FIT" if row["replicate"] in {"a", "b"} else "EVALUATION"
        errors["role_rule_violations"] += int(row["role"] != expected)
        errors["input_hash_missing"] += int(not row.get("input_hashes"))
    by_dataset = defaultdict(list)
    for row in cells:
        if row["role"] == "EVALUATION" and row["eligible_condition"]:
            by_dataset[row["domain"]].append(row)
    for row in curves:
        group = by_dataset[row["domain"]]
        point = next(p for p in km(group, values["real.km_confidence"]) if p[0] == row["horizon"])
        errors["km_max_error"] = max(errors["km_max_error"], *(abs(float(row[key]) - point[idx]) for idx, key in [(3, "survival"), (4, "lower"), (5, "upper")]))
    for row in wiener:
        if row["scenario"] != "WIENER_CONDITION":
            continue
        params = row["parameters"]
        expected = wiener_survival(params, row["condition"], float(row["horizon"]), 1 - values["real.capacity_threshold_ratio"], values["wiener.time_scale_cycles"])
        errors["wiener_max_error"] = max(errors["wiener_max_error"], abs(expected - float(row["survival"])))
    tolerance = values["numerics.recompute_tolerance"] * 100
    errors["within_tolerance"] = max(errors["km_max_error"], errors["wiener_max_error"]) <= tolerance and not any(errors[key] for key in ("duplicate_cells", "role_rule_violations", "input_hash_missing"))
    print(json.dumps(errors, sort_keys=True))
    raise SystemExit(0 if errors["within_tolerance"] else 1)


if __name__ == "__main__":
    main()
