from __future__ import annotations

import json

import pytest
from pathlib import Path

from threshold_reliability.experiments import run_e1, run_e4, run_e5
from threshold_reliability.real_data import validate_role_partition
from threshold_reliability.model import HiddenTruth, IssueContext
from threshold_reliability.run import run


def test_issue_context_cannot_contain_hidden_truth():
    assert not (set(IssueContext.__dataclass_fields__) & set(HiddenTruth.__dataclass_fields__))


def test_e1_emits_disjoint_actual_roles_and_zero_gauge_mismatch(small_registry):
    rows = []
    summaries, traces = run_e1(small_registry, rows.append)
    assert rows
    assert all(trace["roles_disjoint"] for trace in traces)
    assert all(not trace["truth_visible_before_commit"] for trace in traces)
    assert all(summary["equivariant_mismatch_count"] == 0 for summary in summaries)
    assert all(summary["observed_mismatch_count"] == 0 for summary in summaries)
    eval_rows = [row for row in rows if row["role"] == "EVALUATION"]
    assert eval_rows and all(row["outcome_revealed_after_commit"] for row in eval_rows)


def test_e4_truth_is_contained_by_outer_bound(small_registry):
    rows = []
    summaries, _ = run_e4(small_registry, rows.append)
    assert rows
    assert all(summary["contained"] for summary in summaries)


def test_e5_separates_asset_design_and_observability_stops(small_registry):
    rows = []
    summaries, _ = run_e5(small_registry, rows.append)
    diagnoses = {row.get("diagnosis") for row in summaries}
    assert {"ASSET_STOP", "DESIGN_STOP", "OBSERVABILITY_STOP", "CERTIFIABLE", "MODEL_STOP"} <= diagnoses
    invalid = [row for row in rows if row["scenario"] == "INVALID_SEMANTICS"]
    assert len(invalid) == 1
    assert invalid[0]["action"] == "REFUSE" and invalid[0]["fallback"] == "STOP"
    asset_stops = [row for row in rows if row.get("diagnosis") == "ASSET_STOP"]
    assert asset_stops and all(
        row["action"] == "REFUSE" and row["fallback"] == "STOP"
        for row in asset_stops
    )


_SNL = [Path(__file__).resolve().parents[1] / "external_data" / n
        for n in ("SNL NMC.zip", "SNL NCA.zip", "SNL LFP.zip")]


@pytest.mark.skipif(not all(p.is_file() for p in _SNL),
                    reason="SNL archives not in external_data/")
def test_entry_emits_contract_and_refuses_overwrite(registry, tmp_path):
    document = json.loads(registry.path.read_text(encoding="utf-8"))
    document["parameters"]["simulation.n_units"]["value"] = 100
    document["parameters"]["simulation.replicates"]["value"] = 2
    smoke_registry = tmp_path / "smoke_registry.json"
    smoke_registry.write_text(json.dumps(document), encoding="utf-8")
    manifest = run(smoke_registry, tmp_path)
    assert manifest["raw_row_count"] > 0
    assert manifest["cuda_available"] is True
    raw_path = tmp_path / "raw_rows.jsonl"
    first = json.loads(raw_path.open(encoding="utf-8").readline())
    required = {
        "run_id", "experiment", "scenario", "domain", "physical_unit", "role",
        "seed", "threshold_semantics", "horizon", "model", "q_lower", "q_upper",
        "sharp", "identification_route", "action", "fallback",
        "outcome_revealed_after_commit", "status", "registry_hash", "input_hashes",
    }
    assert required <= set(first)
    with pytest.raises(FileExistsError):
        run(smoke_registry, tmp_path)


def test_role_overlap_injection_fails_closed():
    from types import SimpleNamespace
    real_cell = SimpleNamespace(cell_id="injected-cell", replicate="a", role="FIT")
    with pytest.raises(ValueError, match="duplicate physical unit|role overlap"):
        validate_role_partition([real_cell, SimpleNamespace(cell_id="injected-cell", replicate="a", role="EVALUATION")])
