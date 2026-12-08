# Track A — 240-unit controlled benchmark (FAR-C)

Self-contained simulation of a degradation–shock process with 240 physical
units (first 120 calibration, last 120 evaluation; seed 20260730, alpha 0.10,
threshold 1.0, shock probability 0.01, shock size 0.30, mission 20 steps).
It compares certified authorization against point-posterior authorization over
18 stress cells.

| File | Role |
|:--|:--|
| `30_src/finite_asset_certification.py` | Simulation, compatible-drift failure bounds, Clopper–Pearson certification, evaluation; writes `50_results/` |
| `30_src/audit_real_data.py` | Unit-count audit behind the Paderborn (32 bearings, 2,559 recordings) and MIT batch statements; frozen output `50_results/real_data_audit.json` |
| `40_tests/` | Unit tests |
| `50_results/` | Frozen outputs (`controlled_summary.csv` is the source of the manuscript values) |
| `verify_track_a_values.py` | Recomputes the reported values from `controlled_summary.csv` |

```bash
python -m pytest
python 30_src/finite_asset_certification.py   # rewrites 50_results/ deterministically
python verify_track_a_values.py
```

The regenerated CSV files are byte-identical to the frozen ones (check with
`git diff -- 50_results`). The audit script needs the provider data packages:
`python 30_src/audit_real_data.py --paderborn DIR --batch DIR --out audit.json`.
