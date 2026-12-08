from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import platform
from typing import Any

import torch

from .experiments import run_synthetic
from .real_experiments import run_real
from .registry import load_registry


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "06_results"


def _json_default(value: Any):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def run(registry_path: str | Path, output_dir: str | Path = RESULTS_DIR) -> dict[str, Any]:
    registry = load_registry(registry_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    active_names = {
        "raw_rows.jsonl", "summary.csv", "actual_role_trace.jsonl", "run_manifest.json",
        ".raw_rows.jsonl.partial", ".summary.csv.partial",
        ".actual_role_trace.jsonl.partial", ".run_manifest.json.partial",
    }
    occupied = sorted(name for name in active_names if (out / name).exists())
    if occupied:
        raise FileExistsError(f"active results already exist: {occupied}")
    run_id = f"tcr-{registry.sha256[:12]}"
    raw_path = out / ".raw_rows.jsonl.partial"
    raw_count = 0
    with raw_path.open("x", encoding="utf-8") as handle:
        def emit(row: dict[str, object]) -> None:
            nonlocal raw_count
            complete = {
                "run_id": run_id, **row, "registry_hash": registry.sha256,
                "input_hashes": row.get("input_hashes", {}),
            }
            handle.write(json.dumps(complete, sort_keys=True, default=_json_default) + "\n")
            raw_count += 1
        summaries, traces = run_synthetic(registry, emit)
        real_manifest_path = PROJECT_ROOT / "03_data_governance" / "LOCAL_INPUTS.json"
        real_summaries, real_traces, input_manifest = run_real(
            registry, str(real_manifest_path), emit)
        summaries.extend(real_summaries)
        traces.extend(real_traces)

    raw_path.replace(out / "raw_rows.jsonl")

    summary_fields = sorted({key for row in summaries for key in row})
    summary_path = out / ".summary.csv.partial"
    with summary_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow(row)
    summary_path.replace(out / "summary.csv")
    trace_path = out / ".actual_role_trace.jsonl.partial"
    with trace_path.open("x", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps({
                "run_id": run_id, **trace, "registry_hash": registry.sha256,
            }, sort_keys=True) + "\n")
    trace_path.replace(out / "actual_role_trace.jsonl")
    manifest = {
        "run_id": run_id, "track": registry.get("project.track"),
        "registry_path": str(registry.path), "registry_hash": registry.sha256,
        "resolved_parameters": registry.values, "raw_row_count": raw_count,
        "summary_row_count": len(summaries), "role_trace_count": len(traces),
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "input_hashes": input_manifest,
        "authorization": "EXPLORATORY_SYNTHETIC_AND_REAL_OBSERVED_EVENT_ONLY",
    }
    manifest_path = out / ".run_manifest.json.partial"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    manifest_path.replace(out / "run_manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    manifest = run(args.registry, args.output_dir or RESULTS_DIR)
    print(json.dumps({
        "run_id": manifest["run_id"], "raw_row_count": manifest["raw_row_count"],
        "cuda_device": manifest["cuda_device"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
