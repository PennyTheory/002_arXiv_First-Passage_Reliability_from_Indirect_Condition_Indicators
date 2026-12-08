# CET-DRIFT NASA Classic Final Performance Lock

Status: **LOCKED BEFORE LOADING ANY NASA CLASSIC CAPACITY OUTCOME**  
Scope: the battery files under `07_data/14_NASA/02_Battery_Data_Set`; `mill.mat`
is unrelated and excluded.

## Cohort and roles

Duplicate copies of B0025--B0028 have identical SHA-256 hashes and are counted
once. Roles follow complete published experiment groups, never trajectory length
or capacity outcome.

- Platform-adaptation training (12): B0005, B0006, B0007, B0018, B0025--B0032.
- Platform validation (3): B0033, B0034, B0036.
- Locked targets (19): B0038--B0040 and B0041--B0056.

The 15 adaptation/validation cells may supply labels. No target capacity, suffix,
trajectory length, EOL event, or performance score may affect feature definitions,
model fitting, stopping, blending, gates, or thresholds.

## Causal semantics

- A label is the released `Capacity` of a discharge operation.
- Inputs for that label contain operations after the preceding discharge label and
  before the current discharge begins. The current discharge current/time trace is
  excluded because its integral is the capacity label.
- The common exposure vector separately summarizes charge, discharge, and rest by
  charge throughput, energy, duration, Arrhenius thermal dose, current moments,
  voltage, temperature, and operation count. Missing phases receive a mask.
- State is percentage causal running-maximum capacity loss from the first retained
  discharge. All scores begin after at most 12 anchors in the first 20%.

## Frozen CET-DRIFT

- Controlled GRU hidden size 32; non-negative base and sparse jump heads.
- Seeds 71--73; AdamW learning rate 0.002; maximum 160 epochs; patience 20.
- Equal physical-cell loss; robust source median/IQR scaling.
- Prefix empirical-Bayes cell scale, prior strength 1.0, bounds [0.02,20].
- Hyperparameters and architecture are inherited from NASA-PCoE post-unlock
  development. The three validation cells select stopping only.
- Primary prediction is the CET ensemble. Recent-positive-rate and hold-last are
  mandatory comparators. No prefix winner selector is used because it failed in
  development.

## Success and reporting

Confirmation requires all of:

1. equal-cell mean suffix R2 greater than zero;
2. pooled suffix R2 greater than zero;
3. lower NRMSE than recent-positive-rate on at least 14 of 19 targets;
4. one-sided paired Wilcoxon p-value below 0.05.

Report all target cells and experiment groups, mean/median and pooled R2, MAE,
RMSE, NRMSE, endpoint and late-life errors, physical-cell bootstrap intervals,
and sign/Wilcoxon tests. Seeds and time points are not inferential replicates.
With only 15 non-target cells, no 95% split-conformal complete-trajectory claim is
made; 90% intervals may be reported only with their exact finite-sample rank.

## Immutability

The raw manifest, this protocol, loader, model, and runner are hashed before the
first locked-target prediction. Result files refuse overwrite. Any repair after
the first target score is post-unlock and cannot replace the locked conclusion.
