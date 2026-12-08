from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


SCHEMA = (
    "Cycle_Index", "Start_Time", "End_Time", "Test_Time (s)",
    "Min_Current (A)", "Max_Current (A)", "Min_Voltage (V)",
    "Max_Voltage (V)", "Charge_Capacity (Ah)", "Discharge_Capacity (Ah)",
    "Charge_Energy (Wh)", "Discharge_Energy (Wh)",
)
MEMBER_RE = re.compile(
    r"^SNL (?P<chem>NMC|NCA|LFP)/SNL_18650_(?P=chem)_(?P<temp>\d+)C_"
    r"(?P<soc>\d+-\d+)_(?P<charge>[0-9.]+)-(?P<discharge>[0-9.]+)C_"
    r"(?P<rep>[a-d])_cycle_data\.csv$")


@dataclass(frozen=True)
class CellTrajectory:
    dataset: str
    input_sha256: str
    cell_id: str
    chemistry: str
    condition: str
    temperature_c: int
    soc_window: str
    charge_rate_c: float
    discharge_rate_c: float
    replicate: str
    role: str
    cycle: np.ndarray
    capacity_ah: np.ndarray
    ratio: np.ndarray
    damage: np.ndarray
    baseline_ah: float
    event_cycle: float | None
    censor_cycle: float
    raw_rows: int
    eligible_rows: int
    duplicate_cycle_rows: int
    quality_excluded_rows: int
    time_backward_rows: int
    eligible_condition: bool = False


def load_input_manifest(path: str | Path) -> dict[str, dict[str, str]]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(document) != {"schema_version", "inputs"} or document["schema_version"] != "1.0":
        raise ValueError("invalid local input manifest")
    inputs = document["inputs"]
    if set(inputs) != {"SNL_NMC", "SNL_NCA", "SNL_LFP"}:
        raise ValueError("local input manifest IDs are incomplete")
    result = {}
    for logical_id, spec in inputs.items():
        if set(spec) != {"path", "sha256"}:
            raise ValueError(f"{logical_id}: invalid input specification")
        p = Path(spec["path"])
        if not p.is_absolute():
            p = Path(path).parent / p
        p = p.resolve(strict=True)
        digest = hashlib.sha256()
        with p.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != spec["sha256"]:
            raise ValueError(f"{logical_id}: input hash mismatch")
        result[logical_id] = {"path": str(p), "sha256": actual}
    return result


def _parse_member(name: str) -> dict[str, Any]:
    match = MEMBER_RE.match(name)
    if not match:
        raise ValueError(f"unexpected SNL cycle member: {name}")
    values = match.groupdict()
    values["temperature_c"] = int(values["temp"])
    values["charge_rate_c"] = float(values["charge"])
    values["discharge_rate_c"] = float(values["discharge"])
    values["condition"] = (
        f"{values['temp']}C_{values['soc']}_{values['charge']}"
        f"-{values['discharge']}C"
    )
    values["replicate"] = values["rep"]
    return values


def _quality_cell(
    *, dataset: str, digest: str, member: str, payload: bytes,
    baseline_records: int, relative_min: float, relative_max: float,
    threshold: float, window: int, persistence: int,
) -> CellTrajectory:
    meta = _parse_member(member)
    text = io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", newline="")
    reader = csv.DictReader(text)
    if tuple(reader.fieldnames or ()) != SCHEMA:
        raise ValueError(f"{member}: schema mismatch")
    grouped: dict[float, list[tuple[float, float]]] = {}
    raw_rows = 0
    duplicate_rows = 0
    backward_rows = 0
    previous_time = -math.inf
    for row in reader:
        raw_rows += 1
        if None in row:
            raise ValueError(f"{member}: malformed row width")
        try:
            cycle = float(row["Cycle_Index"])
            test_time = float(row["Test_Time (s)"])
            capacity = float(row["Discharge_Capacity (Ah)"])
            numeric = [float(row[column]) for column in SCHEMA[3:]]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{member}: nonnumeric value") from exc
        if not all(math.isfinite(value) for value in [cycle, test_time, *numeric]):
            raise ValueError(f"{member}: nonfinite numeric value")
        if test_time < previous_time:
            backward_rows += 1
        previous_time = max(previous_time, test_time)
        if cycle in grouped:
            duplicate_rows += 1
        grouped.setdefault(cycle, []).append((test_time, capacity))

    sequence = []
    for cycle in sorted(grouped):
        values = grouped[cycle]
        sequence.append((cycle, max(t for t, _ in values), float(np.median([c for _, c in values]))))
    positive = [capacity for _, _, capacity in sequence if capacity > 0.0]
    if len(positive) < baseline_records:
        raise ValueError(f"{member}: insufficient positive baseline records")
    provisional = float(np.median(positive[:baseline_records]))
    kept = [row for row in sequence if row[2] > 0.0 and relative_min <= row[2] / provisional <= relative_max]
    if len(kept) < baseline_records:
        raise ValueError(f"{member}: insufficient quality-filtered records")
    baseline = float(np.median([capacity for _, _, capacity in kept[:baseline_records]]))
    cycles = np.asarray([cycle for cycle, _, _ in kept], dtype=float)
    capacities = np.asarray([capacity for _, _, capacity in kept], dtype=float)
    ratios = capacities / baseline
    damage = 1.0 - ratios
    rolling = []
    for index in range(len(ratios)):
        rolling.append(float(np.median(ratios[max(0, index - window + 1):index + 1])))
    event_index = None
    for index in range(window - 1, len(rolling) - persistence + 1):
        if all(value <= threshold for value in rolling[index:index + persistence]):
            event_index = index
            break
    event_cycle = None if event_index is None else float(cycles[event_index])
    role = "FIT" if meta["replicate"] in {"a", "b"} else "EVALUATION"
    cell_id = Path(member).stem.removesuffix("_cycle_data")
    return CellTrajectory(
        dataset=dataset, input_sha256=digest, cell_id=cell_id,
        chemistry=meta["chem"], condition=meta["condition"],
        temperature_c=meta["temperature_c"], soc_window=meta["soc"],
        charge_rate_c=meta["charge_rate_c"], discharge_rate_c=meta["discharge_rate_c"],
        replicate=meta["replicate"], role=role, cycle=cycles,
        capacity_ah=capacities, ratio=ratios, damage=damage,
        baseline_ah=baseline, event_cycle=event_cycle,
        censor_cycle=float(cycles[-1]), raw_rows=raw_rows,
        eligible_rows=len(kept), duplicate_cycle_rows=duplicate_rows,
        quality_excluded_rows=len(sequence) - len(kept),
        time_backward_rows=backward_rows,
    )


def load_snl(
    manifest_path: str | Path, *, baseline_records: int, relative_min: float,
    relative_max: float, threshold: float, window: int, persistence: int,
) -> tuple[list[CellTrajectory], dict[str, dict[str, str]]]:
    manifest = load_input_manifest(manifest_path)
    cells: list[CellTrajectory] = []
    for dataset, spec in manifest.items():
        with zipfile.ZipFile(spec["path"]) as archive:
            members = [name for name in archive.namelist() if name.endswith("_cycle_data.csv")]
            if not members:
                raise ValueError(f"{dataset}: no cycle data members")
            for member in sorted(members):
                cells.append(_quality_cell(
                    dataset=dataset, digest=spec["sha256"], member=member,
                    payload=archive.read(member), baseline_records=baseline_records,
                    relative_min=relative_min, relative_max=relative_max,
                    threshold=threshold, window=window, persistence=persistence,
                ))
    validate_role_partition(cells)
    counts: dict[tuple[str, str], dict[str, int]] = {}
    for cell in cells:
        key = (cell.dataset, cell.condition)
        counts.setdefault(key, {"FIT": 0, "EVALUATION": 0})[cell.role] += 1
    eligible = {
        key for key, values in counts.items()
        if values["FIT"] >= 2 and values["EVALUATION"] >= 2
    }
    cells = [cell.__class__(**{**cell.__dict__, "eligible_condition": (cell.dataset, cell.condition) in eligible}) for cell in cells]
    return cells, manifest


def validate_role_partition(cells: list[CellTrajectory]) -> None:
    seen: set[str] = set()
    for cell in cells:
        if cell.cell_id in seen:
            raise ValueError(f"duplicate physical unit: {cell.cell_id}")
        seen.add(cell.cell_id)
        expected = "FIT" if cell.replicate in {"a", "b"} else "EVALUATION"
        if cell.role != expected:
            raise ValueError(f"role overlap or mismatch: {cell.cell_id}")
