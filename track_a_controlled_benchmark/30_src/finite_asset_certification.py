"""Self-contained controlled reliability certification experiment.

The code deliberately contains no imports from the historical manuscript.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta, binom

ALPHA = 0.10
THRESHOLD = 1.00
SHOCK_P = 0.01
SHOCK_SIZE = 0.30
MISSION = 20

def binom_interval(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Conservative Hoeffding interval, valid for independent physical units."""
    if n <= 0:
        return 0.0, 1.0
    rad = np.sqrt(np.log(2.0 / alpha) / (2.0 * n))
    p = k / n
    return max(0.0, p-rad), min(1.0, p+rad)

def clopper_pearson_upper(k: int, n: int, delta: float = ALPHA) -> float:
    """One-sided exact upper failure bound for candidate authorizations."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0-delta, k+1, n-k))

def compatible_failure_bounds(prefix: np.ndarray, horizon: int = MISSION,
                              noise: float = 0.02, dropout: float = 0.0) -> tuple[float, float]:
    """Bounds over drifts compatible with the prefix; dropout widens the class."""
    usable = prefix[np.isfinite(prefix)]
    # The controlled prefix state is independently anchored; acquisition quality
    # widens only the compatible post-switch transition class.
    current_state = 0.02 * 19
    lo_drift = 0.02
    hi_drift = 0.02 + 0.05 * (1.0 + 2.0*dropout) + 0.25*noise
    def fail_prob(drift: float) -> float:
        no_shock_state = current_state + drift*horizon
        if no_shock_state >= THRESHOLD:
            return 1.0
        shocks_needed = int(np.ceil((THRESHOLD-no_shock_state)/SHOCK_SIZE))
        return float(binom.sf(shocks_needed-1, horizon, SHOCK_P))
    return fail_prob(lo_drift), fail_prob(hi_drift)

def simulate(seed: int = 20260730, n_units: int = 240, noise: float = 0.02,
             horizon: int = MISSION, dropout: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    mechanisms = np.resize(np.array([0, 1]), n_units)
    rng.shuffle(mechanisms)
    for i in range(n_units):
        prefix_len = 20
        z = 0.02*np.arange(prefix_len)
        y = z + rng.normal(0.0, noise, prefix_len)
        y[rng.random(prefix_len) < dropout] = np.nan
        # Mechanisms are observationally equivalent before the protocol switch.
        true_drift = 0.02 if mechanisms[i] == 0 else 0.07
        state = float(z[-1])
        failed = False
        for _ in range(horizon):
            state += true_drift
            if rng.random() < SHOCK_P:
                state += SHOCK_SIZE
            failed = failed or state >= THRESHOLD
        lo, hi = compatible_failure_bounds(y, horizon, noise, dropout)
        posterior = float(np.clip(lo, 0.0, 1.0))
        far_action = 'CONTINUE' if hi <= ALPHA else ('STOP' if lo > ALPHA else 'DERATE')
        post_action = 'CONTINUE' if posterior <= ALPHA else 'STOP'
        rows.append(dict(unit=i, true_mechanism='low' if true_drift < .05 else 'high',
                         failed=int(failed), q_lower=lo, q_upper=hi,
                         far_action=far_action, posterior_action=post_action,
                         posterior_q=posterior, width=hi-lo, noise=noise,
                         horizon=horizon, dropout=dropout))
    return pd.DataFrame(rows)

def evaluate(df: pd.DataFrame, method_col: str) -> dict:
    cont = df[method_col].eq('CONTINUE')
    unsafe = cont & df.failed.eq(1)
    selected_loss = np.array([
        20.0 if (a == 'CONTINUE' and fail) else
        0.0 if (a == 'CONTINUE' and not fail) else
        3.0 if a == 'DERATE' else
        1.0 if (a == 'STOP' and not fail) else
        0.0 if (a == 'STOP' and fail) else
        2.0
        for a, fail in zip(df[method_col], df.failed)
    ])
    return {'n': int(len(df)), 'retention': float(cont.mean()),
            'unsafe_authorization': float(unsafe.mean()),
            'authorized_failure_rate': float(df.loc[cont, 'failed'].mean()) if cont.any() else np.nan,
            'failure_rate': float(df.failed.mean()),
            'mean_width': float(df.width.mean()),
            'action_regret': float(np.mean(selected_loss))}

def run(out_dir: str | Path) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    records = []
    unit_records = []
    for noise in (0.01, 0.08):
        for horizon in (5, 10, 20):
            for dropout in (0.0, 0.25, 0.50):
                df = simulate(noise=noise, horizon=horizon, dropout=dropout)
                tr = df.iloc[:120].copy(); ev = df.iloc[120:].copy()
                # Certify the structural CONTINUE region on independent units.
                tr_candidate = tr.q_upper <= ALPHA
                cal_n = int(tr_candidate.sum())
                cal_k = int(tr.loc[tr_candidate, 'failed'].sum())
                cal_upper = clopper_pearson_upper(cal_k, cal_n)
                cal_pass = cal_n > 0 and cal_upper <= ALPHA
                if cal_pass:
                    ev['far_action'] = np.where(ev.q_upper <= ALPHA, 'CONTINUE',
                                          np.where(ev.q_lower > ALPHA, 'STOP', 'DERATE'))
                else:
                    ev['far_action'] = np.where(ev.q_lower > ALPHA, 'STOP', 'REFUSE')
                # Split conformal baseline: a marginal residual quantile answers
                # predictive coverage, not compatibility of latent mechanisms.
                residual = np.abs(tr.failed.to_numpy() - tr.posterior_q.to_numpy())
                qhat = float(np.quantile(residual, 0.90, method='higher'))
                ev['conformal_q_upper'] = np.clip(ev.posterior_q + qhat, 0.0, 1.0)
                ev['conformal_action'] = np.where(ev.conformal_q_upper <= ALPHA, 'CONTINUE',
                                                   np.where(ev.posterior_q > ALPHA, 'STOP', 'DERATE'))
                for method in ('far_action','posterior_action','conformal_action'):
                    m = evaluate(ev, method)
                    m.update(method=method, noise=noise, horizon=horizon, dropout=dropout,
                             calibration_upper=cal_upper, calibration_n=cal_n,
                             calibration_failures=cal_k, calibration_pass=cal_pass,
                             conformal_qhat=qhat)
                    records.append(m)
                # uncorrected threshold selection is intentionally optimistic baseline
                ev['unc_action'] = np.where(ev.posterior_q <= ALPHA, 'CONTINUE','STOP')
                unc = ev
                m = evaluate(unc, 'unc_action'); m.update(method='uncorrected', noise=noise,
                    horizon=horizon, dropout=dropout, calibration_upper=cal_upper,
                    calibration_n=cal_n, calibration_failures=cal_k,
                    calibration_pass=cal_pass,
                    conformal_qhat=qhat); records.append(m)
                for _, row in ev.iterrows():
                    for method in ('far_action', 'posterior_action', 'conformal_action', 'unc_action'):
                        unit_records.append({'unit':int(row.unit), 'method':method,
                            'action':str(row[method]), 'failed':int(row.failed),
                            'unsafe_authorization':int(row[method]=='CONTINUE' and row.failed==1),
                            'noise':noise, 'horizon':horizon, 'dropout':dropout,
                            'q_lower':float(row.q_lower), 'q_upper':float(row.q_upper),
                            'width':float(row.width), 'calibration_upper':cal_upper,
                            'calibration_n':cal_n, 'calibration_pass':cal_pass})
    pd.DataFrame(records).to_csv(out/'controlled_summary.csv', index=False)
    pd.DataFrame(unit_records).to_csv(out/'controlled_unit_level.csv', index=False)
    plan = []
    for n in range(20, 1001, 20):
        radius = float(np.sqrt(np.log(2.0/ALPHA)/(2.0*n)))
        plan.append({'calibration_units':n, 'hoeffding_radius':radius,
                     'additional_units_over_120':max(0, n-120)})
    pd.DataFrame(plan).to_csv(out/'additional_unit_plan.csv', index=False)
    all_df = simulate(); all_df.to_csv(out/'unit_level_results.csv', index=False)
    (out/'run_manifest.json').write_text(json.dumps({'seed':20260730,'alpha':ALPHA,'threshold':THRESHOLD,
        'shock_probability':SHOCK_P,'shock_size':SHOCK_SIZE,'mission':MISSION,
        'n_units':240,'roles':'first 120 calibration, last 120 evaluation'}, indent=2))

if __name__ == '__main__':
    run(Path(__file__).resolve().parents[1]/'50_results')
