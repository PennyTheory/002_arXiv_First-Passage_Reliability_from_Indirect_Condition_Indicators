from __future__ import annotations

import json

import pytest

from threshold_reliability.registry import load_registry


def _document(registry):
    return json.loads(registry.path.read_text(encoding="utf-8"))


def test_registry_resolves_all_declared_values(registry):
    assert registry.get("project.track") == "EXPLORATORY"
    assert registry.get("compute.device") == "cuda"
    assert len(registry.values) == len(registry.resolved)


@pytest.mark.parametrize("mutation,match", [
    ("missing", "missing"),
    ("unknown", "unknown"),
    ("wrong_type", "expected int"),
    ("out_of_range", "outside registered range"),
])
def test_registry_error_injection_fails_closed(registry, tmp_path, mutation, match):
    document = _document(registry)
    if mutation == "missing":
        del document["parameters"]["simulation.horizon"]
    elif mutation == "unknown":
        document["parameters"]["simulation.hidden_override"] = dict(
            document["parameters"]["simulation.horizon"])
    elif mutation == "wrong_type":
        document["parameters"]["simulation.horizon"]["value"] = "20"
    else:
        document["parameters"]["decision.alpha"]["value"] = 2.0
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises((TypeError, ValueError), match=match):
        load_registry(path)


def test_registry_rejects_reversed_scientific_order(registry, tmp_path):
    document = _document(registry)
    document["parameters"]["simulation.slow_drift"]["value"] = 0.04
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="slow drift"):
        load_registry(path)

