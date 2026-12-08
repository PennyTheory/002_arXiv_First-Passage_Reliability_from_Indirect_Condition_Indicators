"""Prospectively locked NASA PCoE randomized-use battery cohort."""
from __future__ import annotations

import hashlib
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import config as C
from data.battery_external import RESAMPLE_POINTS, _cycle_features


NASA_ROOT = Path(C.EXTERNAL_DATA_ROOT) / "15_NASA_PCoE"
NASA_CACHE = Path(C.CACHE_DIR) / "nasa_pcoe_prospective_lock_v1_cache.npz"
PROTOCOL_DIR = Path(C.PKG_DIR) / "protocols"
PROTOCOL_FILE = (
    PROTOCOL_DIR / "NASA_PCOE_PROSPECTIVE_PERFORMANCE_LOCK_2026-07-22.md")
RAW_MANIFEST = PROTOCOL_DIR / "NASA_PCOE_RAW_SHA256_2026-07-22.txt"
PROTOCOL_SHA256 = "54146548bd7702313027281414da69a42bf4e334cf9e5902b37b6d1d1356ba09"
MANIFEST_SHA256 = "ca662a227ac65e3ad9e4a6838056f6a22d19bf041939689484e08bf9c06f9436"
RECENT_RANDOM_WALK_STEPS = 16
EXPECTED_MINIMAL_FEATURES = 2 * 3 * (2 * RESAMPLE_POINTS + 4)

NASA_CONDITIONS = {
    **{f"RW{i}": "variable_charge_room_temperature" for i in (1, 2, 7, 8)},
    **{f"RW{i}": "uniform_discharge_room_temperature" for i in range(3, 7)},
    **{f"RW{i}": "randomized_charge_discharge" for i in range(9, 13)},
    **{f"RW{i}": "skew_low_room_temperature" for i in range(13, 17)},
    **{f"RW{i}": "skew_high_room_temperature" for i in range(17, 21)},
    **{f"RW{i}": "skew_low_40C" for i in range(21, 25)},
    **{f"RW{i}": "skew_high_40C" for i in range(25, 29)},
}
NASA_TARGETS = tuple(f"RW{i}" for i in range(1, 29))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _raw_paths():
    paths = {}
    for path in NASA_ROOT.glob("**/data/Matlab/RW*.mat"):
        if path.stem in paths:
            raise ValueError(f"Duplicate NASA cell file: {path.stem}")
        paths[path.stem] = path
    missing = sorted(set(NASA_TARGETS) - set(paths))
    extra = sorted(set(paths) - set(NASA_TARGETS))
    if missing or extra:
        raise FileNotFoundError(f"NASA cohort mismatch; missing={missing}, extra={extra}")
    return paths


def verify_locked_inputs():
    if _sha256(PROTOCOL_FILE) != PROTOCOL_SHA256:
        raise RuntimeError("NASA performance-lock protocol hash mismatch")
    if _sha256(RAW_MANIFEST) != MANIFEST_SHA256:
        raise RuntimeError("NASA raw-data manifest hash mismatch")
    expected = {}
    for line in RAW_MANIFEST.read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        expected[Path(name).stem] = digest
    paths = _raw_paths()
    mismatches = [name for name in NASA_TARGETS
                  if _sha256(paths[name]) != expected[name]]
    if mismatches:
        raise RuntimeError(f"NASA raw-data hash mismatch: {mismatches}")
    return paths


def _aligned_channels(step):
    arrays = [np.asarray(step.get(key, []), float).reshape(-1)
              for key in ("current", "voltage", "temperature")]
    length = min(map(len, arrays), default=0)
    arrays = [values[:length] for values in arrays]
    if length < 2:
        raise ValueError("fewer than two aligned current/voltage/temperature samples")
    finite = np.logical_and.reduce([np.isfinite(values) for values in arrays])
    arrays = [values[finite] for values in arrays]
    if len(arrays[0]) < 2:
        raise ValueError("fewer than two finite aligned samples")
    return arrays


def _capacity_ah(step):
    if str(step.get("comment", "")) != "reference discharge":
        raise ValueError("not a reference discharge")
    if str(step.get("type", "")) != "D":
        raise ValueError("reference record is not a discharge")
    time = np.asarray(step.get("relativeTime", []), float).reshape(-1)
    current = np.asarray(step.get("current", []), float).reshape(-1)
    length = min(len(time), len(current))
    time, current = time[:length], current[:length]
    finite = np.isfinite(time) & np.isfinite(current)
    if finite.sum() < 2:
        raise ValueError("reference record has fewer than two finite samples")
    time, current = time[finite], current[finite]
    order = np.argsort(time, kind="stable")
    capacity = abs(float(np.trapezoid(current[order], time[order]))) / 3600.0
    if not np.isfinite(capacity) or capacity <= 0:
        raise ValueError("reference record has non-positive integrated capacity")
    return capacity


def _operational_features(recent_steps):
    if not recent_steps:
        raise ValueError("no preceding random-walk discharge input")
    channels = [[], [], []]
    contributing_positions = []
    for position, step in recent_steps:
        try:
            aligned = _aligned_channels(step)
        except ValueError:
            continue
        for target, values in zip(channels, aligned):
            target.append(values)
        contributing_positions.append(position)
    if not contributing_positions:
        raise ValueError("no finite preceding random-walk discharge input")
    current, voltage, temperature = [np.concatenate(values) for values in channels]
    return (_cycle_features(current, voltage, temperature),
            contributing_positions[-1])


def _extract_cell(steps, name, condition):
    recent = deque(maxlen=RECENT_RANDOM_WALK_STEPS)
    clusters = defaultdict(lambda: {"capacity": [], "feature": [],
                                    "feature_position": [], "label_position": []})
    exposure = 0
    raw_reference_records = 0
    invalid_reference_records = 0
    for position, step in enumerate(steps):
        comment = str(step.get("comment", ""))
        if comment == "discharge (random walk)":
            exposure += 1
            recent.append((position, step))
            continue
        if comment != "reference discharge":
            continue
        raw_reference_records += 1
        if exposure <= 0 or not recent:
            continue
        try:
            capacity = _capacity_ah(step)
            feature, feature_position = _operational_features(recent)
        except (TypeError, ValueError):
            invalid_reference_records += 1
            continue
        group = clusters[exposure]
        group["capacity"].append(capacity)
        group["feature"].append(feature)
        group["feature_position"].append(feature_position)
        group["label_position"].append(position)

    cycle_index = np.asarray(sorted(clusters), dtype=np.int64)
    valid = [index for index in cycle_index if clusters[int(index)]["capacity"]]
    cycle_index = np.asarray(valid, dtype=np.int64)
    if len(cycle_index) < 5:
        raise ValueError(f"{name}: fewer than five retained diagnostics")
    capacity = np.asarray([
        np.mean(clusters[int(index)]["capacity"]) for index in cycle_index], float)
    features = np.asarray([
        np.mean(clusters[int(index)]["feature"], axis=0) for index in cycle_index],
        np.float32)
    feature_position = np.asarray([
        max(clusters[int(index)]["feature_position"]) for index in cycle_index], int)
    label_position = np.asarray([
        min(clusters[int(index)]["label_position"]) for index in cycle_index], int)
    if not np.all(feature_position < label_position):
        raise ValueError(f"{name}: non-causal feature/label event ordering")
    if not np.all(np.diff(cycle_index) > 0):
        raise ValueError(f"{name}: non-positive physical exposure gap")
    if (not np.all(np.isfinite(features)) or
            features.shape[1] != EXPECTED_MINIMAL_FEATURES):
        raise ValueError(f"{name}: invalid fixed-rank feature matrix {features.shape}")

    loss_percent = 100.0 * np.maximum(capacity[0] - capacity, 0.0) / capacity[0]
    state = np.maximum.accumulate(loss_percent)
    delta = np.r_[0.0, np.diff(state)]
    gaps = np.diff(cycle_index, prepend=cycle_index[0]).astype(float)
    gaps[0] = 1.0
    eol_hits = np.flatnonzero(capacity / capacity[0] <= 0.80)
    return {
        "cond": name, "role": "target", "family": "NASA-PCoE",
        "condition": condition, "X": features, "X_minimal": features,
        "W": state, "W0": float(state[0]), "delta": delta,
        "rate_per_cycle": delta / gaps, "capacity": capacity,
        "cycle_index": cycle_index, "cycle_gap": gaps,
        "feature_last_step_position": feature_position,
        "label_first_step_position": label_position,
        "raw_reference_records": raw_reference_records,
        "invalid_reference_records": invalid_reference_records,
        "technical_replicates_collapsed": int(
            sum(max(0, len(clusters[int(index)]["capacity"]) - 1)
                for index in cycle_index)),
        "eol_observed": bool(len(eol_hits)),
        "eol_cycle_index": (int(cycle_index[eol_hits[0]])
                            if len(eol_hits) else -1),
        "state_definition": "causal_running_max_percentage_capacity_loss",
        "feature_policy": "up_to_16_strictly_pre_reference_random_walk_discharges",
    }


def _save_cache(cells):
    store = {
        "protocol_sha256": PROTOCOL_SHA256,
        "manifest_sha256": MANIFEST_SHA256,
        "protocol_version": "nasa_pcoe_prospective_performance_lock_v1",
    }
    array_keys = (
        "X", "X_minimal", "W", "delta", "rate_per_cycle", "capacity",
        "cycle_index", "cycle_gap", "feature_last_step_position",
        "label_first_step_position",
    )
    scalar_keys = (
        "role", "family", "condition", "raw_reference_records",
        "invalid_reference_records", "technical_replicates_collapsed",
        "eol_observed", "eol_cycle_index", "state_definition", "feature_policy",
    )
    for cell in cells:
        prefix = cell["cond"] + "_"
        for key in array_keys:
            store[prefix + key] = cell[key]
        for key in scalar_keys:
            store[prefix + key] = cell[key]
    np.savez_compressed(NASA_CACHE, **store)


def build_nasa_pcoe_cache(force=False):
    if NASA_CACHE.exists() and not force:
        with np.load(NASA_CACHE) as cached:
            if (str(cached.get("protocol_sha256", "")) == PROTOCOL_SHA256 and
                    str(cached.get("manifest_sha256", "")) == MANIFEST_SHA256):
                return NASA_CACHE
    paths = verify_locked_inputs()
    cells = []
    for name in NASA_TARGETS:
        raw = loadmat(paths[name], simplify_cells=True)["data"]
        cell = _extract_cell(raw["step"], name, NASA_CONDITIONS[name])
        cells.append(cell)
        print(f"[nasa-lock-cache] {name}: n={len(cell['W'])}, "
              f"condition={cell['condition']}, eol={cell['eol_observed']}",
              flush=True)
    _save_cache(cells)
    return NASA_CACHE


def get_nasa_pcoe_dataset(name):
    if name not in NASA_TARGETS:
        raise KeyError(name)
    build_nasa_pcoe_cache()
    array_keys = (
        "X", "X_minimal", "W", "delta", "rate_per_cycle", "capacity",
        "cycle_index", "cycle_gap", "feature_last_step_position",
        "label_first_step_position",
    )
    scalar_keys = (
        "role", "family", "condition", "raw_reference_records",
        "invalid_reference_records", "technical_replicates_collapsed",
        "eol_observed", "eol_cycle_index", "state_definition", "feature_policy",
    )
    with np.load(NASA_CACHE) as cached:
        prefix = name + "_"
        cell = {"cond": name}
        for key in array_keys:
            cell[key] = np.asarray(cached[prefix + key])
        for key in scalar_keys:
            cell[key] = cached[prefix + key].item()
    cell["W0"] = float(cell["W"][0])
    return cell
