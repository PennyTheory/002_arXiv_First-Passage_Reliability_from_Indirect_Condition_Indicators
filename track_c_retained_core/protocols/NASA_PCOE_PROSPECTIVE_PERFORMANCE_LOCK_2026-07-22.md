# NASA PCoE Prospective Performance Lock

Status: **LOCKED BEFORE ANY NASA MODEL FIT OR PREDICTIVE SCORE**  
Lock time: `2026-07-22T16:32:04Z`  
Purpose: independent confirmation of the post-lock battery generalization
hypothesis developed on HAIRLAB and MIT-Severson.

## Permitted pre-lock knowledge

Only structural quality control was inspected: file/schema availability, event
labels, reference-capacity count, EOL/censoring availability, and deterministic
bad-record identification. No model was fitted to NASA, no NASA prediction was
generated, and no feature, parameter, split, or success rule was chosen from a
NASA predictive score. This cohort must be described as prospectively locked for
performance, not as raw data that were never opened.

## Raw cohort and integrity

- Use the 28 MATLAB files `RW1.mat` through `RW28.mat` exactly once. R data files
  duplicate the MATLAB content and are ignored.
- All 28 cells are targets. No NASA label may enter fitting, feature scaling,
  early stopping, hyperparameter selection, fusion selection, or calibration.
- Raw hashes are frozen in `NASA_PCOE_RAW_SHA256_2026-07-22.txt`; any mismatch
  invalidates the confirmatory run.
- Conditions are reported without pooling away failures: variable-charge room
  temperature (`RW1,2,7,8`), uniform room temperature (`RW3-6`), randomized
  charge/discharge (`RW9-12`), skew-low room temperature (`RW13-16`), skew-high
  room temperature (`RW17-20`), skew-low 40 C (`RW21-24`), and skew-high 40 C
  (`RW25-28`).

## Deterministic event semantics

1. Parse `data.step` in recorded order. Increment the physical exposure counter
   for every exact `comment == "discharge (random walk)"` event.
2. A reference label is admissible only when `comment == "reference discharge"`,
   `type == "D"`, aligned time/current arrays contain at least two finite values,
   and trapezoidal absolute current integration is strictly positive. This rule
   removes the known zero-current records in `RW17`, `RW18`, and `RW19` without
   naming outcomes in code.
3. Reference records sharing the same exposure counter are technical replicates.
   Average their integrated Ah labels into one diagnostic; they are never counted
   as independent time points or cells.
4. Retain only diagnostics with a positive exposure counter. For each retained
   diagnostic, concatenate voltage/current/temperature from at most the 16 most
   recent, strictly preceding random-walk discharge events and apply the already
   frozen 16-point/channel fixed-rank `_cycle_features` transform. No reference-
   discharge trace contributes to an input.
5. Capacity is `abs(trapezoid(current, relativeTime))/3600` Ah and is label only.
   Raw/reference duration, sample count, capacity, future events, endpoint, and
   EOL are excluded from inputs.
6. State is the causal running maximum of percentage capacity loss relative to
   the first retained capacity: `W=100*cummax(max(C0-C,0))/C0`. The first state is
   therefore zero and uses only the first available reference label.
7. `cycle_index` is the cumulative random-walk discharge-event count;
   `cycle_gap` is its positive difference. Rates are per true exposure count.
8. The 80% EOL event is the first retained diagnostic with `C/C0 <= 0.80`.
   Cells without such an observation are right-censored. All measured post-EOL
   diagnostics remain in the state-trajectory endpoint because NASA intentionally
   measured them; EOL event and censoring summaries are reported separately.

## Frozen source information and models

- Training cells: the 36 MIT-Severson `source` cells already fixed in
  `data/battery_external.py`.
- Validation/early stopping: the 43 MIT-Severson `validation` cells only.
- Interval calibration and prefix-scale reference: the 20 MIT-Severson
  `calibration` cells only. Cross-dataset exchangeability is not assumed, so NASA
  coverage is an empirical stress test rather than a finite-sample guarantee.
- Convert MIT states to the same percentage-loss unit using each cell's first
  retained capacity. This uses no endpoint.
- Prefix anchors: at most 12 index-spaced anchors through 20% of each NASA
  trajectory. All scores begin strictly after the final anchor.
- Hierarchical tree: 10 seed models (`61-70`), 160 trees each,
  `min_samples_leaf=4`, `max_features=0.7`, empirical-Bayes
  `prior_strength=1.0`; equal physical-cell training weights.
- GRU: seeds `61,62,63`, window 8, hidden size 48, 160 maximum epochs, patience
  20, batch size 256, AdamW learning rate `1e-3`; MIT validation stopping only.
- Primary prediction: seed-ensemble tree/GRU fusion with fixed tree weight 0.50,
  inherited from the MIT validation selection in T35. NASA cannot change it.
- Secondary predictions: hierarchical tree ensemble, GRU ensemble, hold-last,
  and the median of the last three positive prefix-anchor rates computed against
  physical `cycle_index` gaps.
- Prefix rejection: the already fixed rank test of absolute log random-scale
  deviation against MIT calibration cells, rejecting at `p <= 0.05`.

## Metrics, inference, and success rule

- Primary estimand: equal-cell mean suffix normalized RMSE of the fixed fusion
  across all 28 physical cells.
- Confirmation requires all of: fusion equal-cell mean `R2 > 0`; fusion pooled
  `R2 > 0`; fusion improves normalized RMSE over recent-positive-rate on at least
  19 of 28 cells; and the one-sided paired Wilcoxon test for lower normalized
  RMSE has `p < 0.05`.
- Report mean/median cell R2, pooled R2, MAE, RMSE, normalized RMSE, relative MAE,
  late-life weighted RMSE, endpoint error, per-condition summaries, physical-cell
  bootstrap 95% intervals, prefix rejection/selection coverage, and all 28 cell
  rows. Seeds and diagnostic points are not inferential replicates.
- R2 is undefined rather than forced when a suffix has fewer than two distinct
  truth values. Such cells remain in all absolute-error summaries.
- Report 80% EOL event/censoring counts, but do not claim a survival endpoint or
  impute EOL for censored `RW` cells.
- No post-run model repair, feature change, threshold change, cell deletion, or
  relabelling is permitted. Any later method is explicitly exploratory and must
  use a new table and protocol version.

## Pre-lock implementation/result fingerprints

The following existed before this lock and fix the source-side behavior:

```text
59a672959d8c9e88ba3c871b73acc04b81a8a89ccabda8784cc78d2c303909ac  data/battery_external.py
44f42525c22acff60d679917617c5a5df58f8e64d1cd3bb793a8f75cc8c5075c  data/battery_generalization.py
f941ca1c56449d5d184e428ccb8fcb036430d1b3d135bc9c062833b7b02b8927  drift/battery_hierarchical.py
5f50e596c1e7a55040cf752a405de74e6e2d7fa1157b5da9af977416da692d39  drift/battery_sequence.py
29e62ce1039a2ffe5b84d181abd128d74ba923bead84e943b992ca45f4841d1b  experiments/run_battery_generalization_diagnostic.py
546cb07c6d77850b59162f3cd7ff74b9368cbd7629a120207c4d5ccaa1e04b4b  experiments/run_battery_sequence_baseline.py
e54383ba62ccf48e8a7f9b2041a3e802be5ee979c45eb956c33d7a5414d761b7  experiments/run_battery_validated_fusion.py
63971a0fed3d2b8d091b269125addba35683099086908ccbaa74144d97aebbd4  T32 workbook
cb1fb117b760ed973a419eead33ca5756674c9af4a9c3f2443dffc122561904a  T34 workbook
7e8324d48059efab113b7e3be66e26e134f6f4d719089e61750823389a218c7e  T35 workbook
```
