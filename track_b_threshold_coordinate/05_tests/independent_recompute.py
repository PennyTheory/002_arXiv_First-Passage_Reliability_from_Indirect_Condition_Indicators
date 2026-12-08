from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def tail(n: int, p: float, minimum: int) -> float:
    if minimum <= 0:
        return 1.0
    if minimum > n:
        return 0.0
    return sum(comb(n, k) * p**k * (1.0 - p)**(n-k)
               for k in range(minimum, n + 1))


def failure(reg, drift, threshold, multiplier=1.0):
    initial = reg["simulation.initial_state"]
    horizon = reg["simulation.horizon"]
    p = reg["simulation.shock_probability"]
    size = reg["simulation.shock_size"]
    deterministic = initial + drift * multiplier * horizon
    if deterministic >= threshold:
        return 1.0
    needed = int((threshold - deterministic + size - 1e-15) // size)
    return max(0.0, min(1.0, tail(horizon, p, needed)))


def bridge(z, q):
    return z + q * z * z


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--registry", required=True)
    args = parser.parse_args()
    results = Path(args.results)
    document = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    reg = {name: spec["value"] for name, spec in document["parameters"].items()}
    e1_rows = e4_groups = e5_rows = 0
    max_bound_error = 0.0
    max_frechet_violation = 0.0
    max_resource_error = 0.0
    mismatches = 0
    groups = {}
    population_lower = max(
        0.0,
        (reg["competing.soft_survival"] - reg["competing.margin_half_width"])
        + (reg["competing.hard_survival"] - reg["competing.margin_half_width"])
        - 1.0,
    )
    population_upper = min(
        reg["competing.soft_survival"] + reg["competing.margin_half_width"],
        reg["competing.hard_survival"] + reg["competing.margin_half_width"],
    )
    for line in (results / "raw_rows.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if row["experiment"] == "E1":
            e1_rows += 1
            if row["pathwise_mismatch"] not in (None, 0):
                mismatches += int(row["pathwise_mismatch"])
            if row["threshold_semantics"] == "PHYSICAL_PROXY":
                values = [
                    failure(reg, drift, bridge(reg["simulation.threshold"], q))
                    for drift in (reg["simulation.slow_drift"], reg["simulation.fast_drift"])
                    for q in reg["simulation.bridge_curvatures"]
                ]
            else:
                values = [failure(reg, drift, reg["simulation.threshold"])
                          for drift in (reg["simulation.slow_drift"], reg["simulation.fast_drift"])]
            max_bound_error = max(
                max_bound_error,
                abs(row["q_lower"] - min(values)),
                abs(row["q_upper"] - max(values)),
            )
        elif row["experiment"] == "E4":
            key = (row["seed"], row["scenario"])
            groups.setdefault(key, [0, 0, 0, 0])
            groups[key][0] += int(row["soft_survival"])
            groups[key][1] += int(row["hard_survival"])
            groups[key][2] += int(row["joint_survival"])
            groups[key][3] += 1
            max_frechet_violation = max(
                max_frechet_violation,
                abs(row["joint_outer_lower"] - population_lower),
                abs(row["joint_outer_upper"] - population_upper),
            )
        elif row["experiment"] == "E5" and row["scenario"] != "INVALID_SEMANTICS":
            e5_rows += 1
            drifts = row["candidate_drifts"]
            curvatures = row["candidate_curvatures"]
            values = [
                failure(reg, drift, bridge(reg["simulation.threshold"], q))
                for drift in drifts for q in curvatures
            ]
            max_resource_error = max(max_resource_error,
                                     abs(row["structural_upper"] - max(values)))
    expected_joint = {
        "COMONOTONE": min(
            reg["competing.soft_survival"], reg["competing.hard_survival"]
        ),
        "INDEPENDENT": (
            reg["competing.soft_survival"] * reg["competing.hard_survival"]
        ),
        "COUNTERMONOTONE": max(
            0.0,
            reg["competing.soft_survival"]
            + reg["competing.hard_survival"]
            - 1.0,
        ),
    }
    for (seed, mode), (s, h, j, n) in groups.items():
        soft = s / n
        hard = h / n
        joint = j / n
        empirical_lower = max(0.0, soft + hard - 1.0)
        empirical_upper = min(soft, hard)
        theoretical_joint = expected_joint[mode]
        max_frechet_violation = max(
            max_frechet_violation,
            max(0.0, empirical_lower - joint, joint - empirical_upper),
            max(
                0.0,
                population_lower - theoretical_joint,
                theoretical_joint - population_upper,
            ),
        )
    report = {
        "e1_rows": e1_rows,
        "e4_groups": len(groups),
        "e5_rows": e5_rows,
        "pathwise_mismatch_total": mismatches,
        "max_e1_bound_error": max_bound_error,
        "max_e4_outer_violation": max_frechet_violation,
        "max_e5_structural_error": max_resource_error,
        "within_tolerance": max(
            max_bound_error, max_frechet_violation, max_resource_error
        ) <= reg["numerics.recompute_tolerance"] * 100,
    }
    print(json.dumps(report, sort_keys=True))
    if not report["within_tolerance"] or mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
