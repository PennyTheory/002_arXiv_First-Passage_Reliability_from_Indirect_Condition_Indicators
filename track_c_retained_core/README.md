# Track C — four-domain retained core

Package layout: `config.py`, `data/` (loaders), `drift/` (methods),
`experiments/` (one runner per evidence stage), `figures/style.py`, `tests/`,
`protocols/` (hash-locked protocol files checked by the NASA loaders).
`results/tables/` and `results/figures/` hold the frozen workbooks and figures
that the manuscript reports.

## Verify the reported values

```bash
python -m pytest
python verify_track_c_values.py                # reads results/tables
```

## Regenerate

Raw data go under `external_data/` (see `external_data/README.md`). Write new
outputs to a fresh directory so that the frozen ones stay untouched (several
locked runners refuse to overwrite existing results):

```bash
export DRIFT_RESULTS_DIR=$PWD/runs/check
```

Run the stages in this order; later stages read earlier workbooks from
`$DRIFT_RESULTS_DIR/tables`.

| # | Command (`python experiments/<name>.py`) | Outputs | Manuscript |
|:--|:--|:--|:--|
| 1 | `run_causal_prefix`, then `run_phm_causal_selected` | T14, T16 | PHM2010 causal prefixes, Fig. 3 |
| 2 | `run_identified_envelopes` | T18, F36 | Partial-identification envelopes, Fig. 4 |
| 3 | `run_safe_mechanism_selector`, then `report_selective_risk` | T27, T26 | XJTU-SY transport |
| 4 | `run_femto_v3_conformal` | T22 | FEMTO trajectory widths |
| 5 | `run_exchangeable_pde_conformal` | T25 | PDE exchangeable calibration |
| 6 | `run_battery_external_locked` | T29 | HAIRLAB / MIT locked tests |
| 7 | `run_nasa_pcoe_prospective_confirmatory`, `run_nasa_pcoe_postunlock_shape_diagnostic` | T37, T38, T40 | NASA PCoE |
| 8 | `run_cet_drift_nasa_classic_locked` | T44 | NASA classic |
| 9 | `run_bridge_drift_crossfit`, then `plot_bridge_drift` | T47, T48, F38 | Battery observation–state separation, Fig. 6 |
| 10 | `run_end_to_end_identification` | T51–T54, F40 | Table 5, Table 6, Fig. 5 |
| 11 | `run_estimand_aware_upgrade` | T55–T58, F43, F45 | Figs. 7–8 |
| 12 | `run_adaptive_trajectory_calibration` | T59, T60 | Adaptive sets |
| 13 | `run_post_selection_validity` | T61–T64, F48, F51 | Figs. 9, 11; 34-cell comparison |

Seeds and epochs default to the manuscript settings; several runners accept
environment overrides for quick checks (e.g. `CAUSAL_SEEDS`, `CAUSAL_EPOCHS`).
A CUDA GPU is used when available. Neural-network stages retrain from scratch,
so regenerated values agree with the frozen workbooks up to numerical
nondeterminism; `python verify_track_c_values.py --tables $DRIFT_RESULTS_DIR/tables`
compares them with the manuscript.

### Frozen-only workbook

`results/tables/T21_safe_mechanism_selector.xlsx` comes from the frozen pre-XJTU
run of the mechanism selector, before XJTU-SY was added. It is the source of the
FEMTO-v3 values (R² 0.282, normalized RMSE 0.191) and the reaction–diffusion
transfer values (R² 0.991 ± 0.012 interpolation, 0.964 ± 0.029 extrapolation).
The current `run_safe_mechanism_selector.py` is the post-unlock version, which
adds XJTU-SY and writes T27 instead; T21 is shipped as a frozen result.
