"""Verify controlled-benchmark manuscript values against its summary CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=Path(__file__).resolve().parent / "50_results",
        help="Directory containing controlled_summary.csv",
    )
    args = parser.parse_args()
    summary = pd.read_csv(args.results / "controlled_summary.csv")
    grouped = summary.groupby("method").mean(numeric_only=True)
    checks: list[tuple[str, bool, object, object]] = []

    def add_rounded(label: str, method: str, column: str, digits: int,
                    expected: float) -> None:
        actual = round(float(grouped.loc[method, column]), digits)
        checks.append((label, actual == expected, expected, actual))

    add_rounded("far_unsafe_authorization", "far_action",
                "unsafe_authorization", 4, 0.0046)
    add_rounded("posterior_unsafe_authorization", "posterior_action",
                "unsafe_authorization", 3, 0.144)
    add_rounded("far_retention", "far_action", "retention", 3, 0.278)
    add_rounded("posterior_retention", "posterior_action", "retention", 3, 0.667)
    add_rounded("conformal_unsafe_authorization", "conformal_action",
                "unsafe_authorization", 4, 0.0056)
    add_rounded("conformal_retention", "conformal_action", "retention", 3, 0.333)

    for method, expected in (
        ("far_action", 0.0167),
        ("posterior_action", 0.2167),
    ):
        retained = summary[
            summary["method"].eq(method) & summary["retention"].gt(0)
        ]
        actual = round(float(retained["authorized_failure_rate"].mean()), 4)
        checks.append((f"{method}_conditional_failure_nonzero_retention",
                       actual == expected, expected, actual))

    far_unsafe = float(grouped.loc["far_action", "unsafe_authorization"])
    posterior_unsafe = float(grouped.loc["posterior_action", "unsafe_authorization"])
    unsafe_ratio = posterior_unsafe / far_unsafe
    checks.append(("posterior_to_far_unsafe_rate_ratio", unsafe_ratio > 30,
                   ">30", round(unsafe_ratio, 1)))

    far_retention = float(grouped.loc["far_action", "retention"])
    posterior_retention = float(grouped.loc["posterior_action", "retention"])
    retention_ratio = round(posterior_retention / far_retention, 1)
    checks.append(("posterior_to_far_retention_ratio", retention_ratio == 2.4,
                   2.4, retention_ratio))

    horizon_five = summary[
        summary["method"].eq("far_action")
        & summary["horizon"].eq(5)
        & summary["calibration_pass"].astype(bool)
    ]
    h5_min = float(horizon_five["retention"].min())
    h5_max = float(horizon_five["retention"].max())
    h5_actual = {"passing_cells": len(horizon_five),
                 "retention_min": h5_min, "retention_max": h5_max}
    checks.append(("horizon5_all_calibration_pass_cells_full_retention",
                   bool(len(horizon_five) and h5_min == h5_max == 1.0),
                   "all passing cells retain 1.0", h5_actual))

    horizon_ten = summary[
        summary["method"].eq("far_action") & summary["horizon"].eq(10)
    ]
    h10_no_rank = bool(
        len(horizon_ten)
        and horizon_ten["calibration_n"].eq(0).all()
        and horizon_ten["calibration_pass"].eq(False).all()
        and horizon_ten["retention"].eq(0).all()
    )
    h10_actual = {
        "cells": len(horizon_ten),
        "calibration_n": sorted(horizon_ten["calibration_n"].unique().tolist()),
        "retention": sorted(horizon_ten["retention"].unique().tolist()),
    }
    checks.append(("horizon10_far_no_calibration_candidates_or_retention",
                   h10_no_rank, "all cells have no candidates and zero retention",
                   h10_actual))

    high_noise_h5 = summary[
        summary["method"].eq("far_action")
        & summary["noise"].eq(0.08)
        & summary["horizon"].eq(5)
    ].groupby("dropout")["mean_width"].mean()
    widths = {float(dropout): float(width)
              for dropout, width in high_noise_h5.items()}
    checks.append(("short_horizon_projected_width_varies_with_dropout",
                   len(set(widths.values())) > 1, "width changes across dropout levels",
                   widths))

    passed = 0
    for label, ok, expected, actual in checks:
        status = "PASS" if ok else "FAIL"
        passed += int(ok)
        print(f"{status} {label} expected={expected} actual={actual}")
    print(f"{passed}/{len(checks)} checks passed")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
