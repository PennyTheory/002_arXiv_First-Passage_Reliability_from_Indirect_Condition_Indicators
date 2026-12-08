# Track B — threshold-coordinate extension (E1–E5, SNL)

| Experiment | Content | Data |
|:--|:--|:--|
| E1 | Pathwise first-passage invariance under admissible gauges; proxy disagreement | simulated |
| E2 | Kaplan–Meier observed-event envelopes for SNL NMC/NCA/LFP | SNL |
| E3 | Nonlinear-Wiener comparator on the same SNL events | SNL |
| E4 | Fréchet containment of competing-risk bounds (36 groups) | simulated |
| E5 | Vector evidence plan / reachable actions (14/144 baseline changes) | simulated |

All parameters are in `01_parameter_registry/PARAMETERS.json` (SHA-256
`3f5af805cc1a0d7961b891330e008bb0e9aa132744c33775f931d41c9f2a8024`; the run id
`tcr-3f5af805cc1a` is derived from it).

| Path | Role |
|:--|:--|
| `04_src/threshold_reliability/` | `model.py`, `experiments.py` (E1, E4, E5), `real_data.py`, `real_experiments.py` (E2, E3), `registry.py`, `run.py` |
| `04_src/run_project.py` | Entry point |
| `05_tests/` | Unit tests and two independent recomputation scripts |
| `06_results/` | Frozen `summary.csv`, `actual_role_trace.jsonl`, `run_manifest.json` |
| `03_data_governance/LOCAL_INPUTS.json` | SNL input paths and checksums (see `external_data/README.md`) |

```bash
python -m pytest

# Full run (synthetic + SNL). The runner refuses to overwrite existing results,
# so write to a fresh directory.
python 04_src/run_project.py --registry 01_parameter_registry/PARAMETERS.json --output-dir runs/check
diff runs/check/summary.csv 06_results/summary.csv

# Independent recomputation from the raw rows
python 05_tests/independent_recompute.py --results runs/check
python 05_tests/independent_recompute_real.py --results runs/check
```

The full run writes about 1.4 million rows (`raw_rows.jsonl`, 1.1 GB), which are
not shipped. To redraw Figs. 12–15, point `TCR_RESULTS_DIR` at `runs/check`
and run the scripts in `../manuscript_figures/`.
