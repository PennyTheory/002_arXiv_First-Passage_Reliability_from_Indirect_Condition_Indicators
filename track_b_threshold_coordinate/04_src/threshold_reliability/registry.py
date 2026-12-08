from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED_KEYS = frozenset({
    "competing.hard_survival", "competing.margin_half_width",
    "competing.soft_survival", "compute.device", "compute.dtype",
    "decision.alpha", "decision.cost_continue", "decision.cost_derate",
    "decision.cost_refuse", "decision.cost_stop", "decision.delta",
    "decision.failure_cost", "numerics.recompute_tolerance", "project.seed",
    "project.track", "real.capacity_baseline_records",
    "real.capacity_relative_max", "real.capacity_relative_min",
    "real.capacity_threshold_ratio", "real.km_confidence",
    "real.min_evaluation_units_per_condition",
    "real.min_fit_units_per_condition", "real.snl_role_rule",
    "real.milling_threshold_mm", "real.threshold_persistence",
    "real.threshold_rolling_window", "simulation.anchor_allowed_counts",
    "simulation.asset_counts", "simulation.bridge_curvatures",
    "simulation.calibration_fraction", "simulation.derate_multiplier",
    "simulation.extreme_drift", "simulation.fast_drift",
    "simulation.horizon", "simulation.initial_state", "simulation.n_units",
    "simulation.prefix_length", "simulation.protocol_edge_counts",
    "simulation.replicates", "simulation.shock_probability",
    "simulation.shock_size", "simulation.slow_drift",
    "simulation.threshold", "wiener.clock_exponent_bounds",
    "wiener.max_iterations", "wiener.positive_parameter_floor",
    "wiener.max_points_per_unit", "wiener.positive_parameter_ceiling",
    "wiener.time_scale_cycles",
})


@dataclass(frozen=True)
class Registry:
    path: Path
    sha256: str
    values: dict[str, Any]
    resolved: dict[str, dict[str, Any]]

    def get(self, key: str) -> Any:
        if key not in self.values:
            raise KeyError(f"unregistered parameter: {key}")
        return self.values[key]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_range(name: str, value: Any, bounds: Any) -> None:
    if not isinstance(bounds, list) or len(bounds) != 2 or not all(
            _is_number(item) for item in bounds):
        raise ValueError(f"{name}: range must contain two numeric bounds")
    low, high = bounds
    values = value if isinstance(value, list) else [value]
    if low > high or any(not low <= item <= high for item in values):
        raise ValueError(f"{name}: value is outside registered range")


def _validate_parameter(name: str, spec: Any) -> Any:
    required = {"type", "value", "unit", "scope", "classification", "rationale"}
    if not isinstance(spec, dict) or not required.issubset(spec):
        raise ValueError(f"{name}: incomplete parameter specification")
    kind, value = spec["type"], spec["value"]
    if kind == "int":
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name}: expected int")
    elif kind == "float":
        if not _is_number(value):
            raise TypeError(f"{name}: expected float")
        value = float(value)
    elif kind == "enum":
        choices = spec.get("choices")
        if not isinstance(value, str) or not isinstance(choices, list) or value not in choices:
            raise ValueError(f"{name}: invalid enum value")
    elif kind in {"int_list", "float_list"}:
        if not isinstance(value, list) or not value:
            raise TypeError(f"{name}: expected nonempty list")
        if kind == "int_list" and any(
                not isinstance(item, int) or isinstance(item, bool) for item in value):
            raise TypeError(f"{name}: expected int list")
        if kind == "float_list" and any(not _is_number(item) for item in value):
            raise TypeError(f"{name}: expected float list")
        if kind == "float_list":
            value = [float(item) for item in value]
    else:
        raise ValueError(f"{name}: unknown parameter type {kind!r}")
    if "range" in spec:
        _validate_range(name, value, spec["range"])
    if spec["classification"] not in {"scientific", "operational"}:
        raise ValueError(f"{name}: invalid classification")
    if not isinstance(spec["rationale"], str) or not spec["rationale"].strip():
        raise ValueError(f"{name}: rationale is required")
    return value


def load_registry(path: str | Path) -> Registry:
    registry_path = Path(path).resolve(strict=True)
    payload = registry_path.read_bytes()
    document = json.loads(payload)
    if set(document) != {"schema_version", "parameters"}:
        raise ValueError("registry top-level keys are invalid")
    if document["schema_version"] != "1.0" or not isinstance(document["parameters"], dict):
        raise ValueError("unsupported registry schema")
    actual = set(document["parameters"])
    if actual != EXPECTED_KEYS:
        missing = sorted(EXPECTED_KEYS - actual)
        unknown = sorted(actual - EXPECTED_KEYS)
        raise ValueError(f"registry key mismatch; missing={missing}, unknown={unknown}")
    values = {
        name: _validate_parameter(name, spec)
        for name, spec in document["parameters"].items()
    }
    if values["real.capacity_relative_min"] >= values["real.capacity_relative_max"]:
        raise ValueError("capacity quality bounds are reversed")
    if values["simulation.slow_drift"] >= values["simulation.fast_drift"]:
        raise ValueError("slow drift must be smaller than fast drift")
    if values["simulation.fast_drift"] >= values["simulation.extreme_drift"]:
        raise ValueError("fast drift must be smaller than extreme drift")
    return Registry(
        path=registry_path,
        sha256=hashlib.sha256(payload).hexdigest(),
        values=values,
        resolved=document["parameters"],
    )
