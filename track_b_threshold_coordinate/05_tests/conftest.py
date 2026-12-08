from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from threshold_reliability.registry import load_registry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PROJECT_ROOT / "01_parameter_registry" / "PARAMETERS.json"


@pytest.fixture
def registry():
    return load_registry(REGISTRY_PATH)


@pytest.fixture
def small_registry(registry):
    values = dict(registry.values)
    values["simulation.n_units"] = 200
    values["simulation.replicates"] = 2
    return replace(registry, values=values)

