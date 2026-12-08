import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'30_src'))
from finite_asset_certification import compatible_failure_bounds, simulate, evaluate, clopper_pearson_upper

def test_bounds_ordered_and_bounded():
    y = 0.02*np.arange(20)
    lo, hi = compatible_failure_bounds(y)
    assert 0 <= lo <= hi <= 1

def test_dropout_does_not_narrow_upper_bound():
    y = 0.02*np.arange(20)
    assert compatible_failure_bounds(y, dropout=.5)[1] >= compatible_failure_bounds(y)[1]

def test_physical_unit_count_and_determinism():
    a = simulate(seed=7, n_units=12)
    b = simulate(seed=7, n_units=12)
    assert len(a) == 12 and a.equals(b)

def test_evaluate_empty_retention_is_safe():
    d = simulate(seed=3, n_units=8)
    d['action'] = 'STOP'
    out = evaluate(d, 'action')
    assert out['retention'] == 0 and out['unsafe_authorization'] == 0
    assert np.isnan(out['authorized_failure_rate'])

def test_evaluate_reports_action_regret():
    d = simulate(seed=4, n_units=10)
    d['action'] = 'CONTINUE'
    out = evaluate(d, 'action')
    assert 'action_regret' in out and out['action_regret'] >= 0

def test_exact_calibration_bound_handles_zero_and_empty_counts():
    assert clopper_pearson_upper(0, 0) == 1.0
    assert 0 < clopper_pearson_upper(0, 120) < 0.10
