import numpy as np

from data.battery_external import (
    HAIRLAB_CALIBRATION, HAIRLAB_SOURCE, HAIRLAB_TARGET, HAIRLAB_VALIDATION,
    HAIRLAB_ROOT, MIT_CALIBRATION, MIT_SOURCE, MIT_TARGET, MIT_VALIDATION,
    _resolve_hairlab_root,
    _cycle_features,
)
from experiments.run_battery_external_locked import _finite_quantile


def test_locked_split_counts_and_disjointness():
    hair = [set(x) for x in (HAIRLAB_SOURCE, HAIRLAB_VALIDATION,
                             HAIRLAB_CALIBRATION, HAIRLAB_TARGET)]
    mit = [set(x) for x in (MIT_SOURCE, MIT_VALIDATION, MIT_CALIBRATION, MIT_TARGET)]
    assert list(map(len, hair)) == [30, 6, 23, 15]
    assert list(map(len, mit)) == [36, 43, 20, 20]
    assert len(set.union(*hair)) == sum(map(len, hair))
    assert len(set.union(*mit)) == sum(map(len, mit))


def test_hairlab_root_honours_environment_override(tmp_path, monkeypatch):
    (tmp_path / "1-1.pkl").write_bytes(b"")
    monkeypatch.setenv("DRIFT_HAIRLAB_ROOT", str(tmp_path))
    assert _resolve_hairlab_root() == tmp_path


def test_curve_features_have_fixed_size_and_ignore_record_length():
    short = np.linspace(-2, 2, 40)
    long = np.linspace(-2, 2, 400)
    short_features = _cycle_features(short, 3.5 + 0.1 * np.sin(short))
    long_features = _cycle_features(long, 3.5 + 0.1 * np.sin(long))
    assert short_features.shape == long_features.shape == (144,)
    assert np.all(np.isfinite(short_features))


def test_trajectory_conformal_quantile_rank():
    quantile, rank = _finite_quantile(np.arange(20.0), alpha=0.05)
    assert rank == 20
    assert quantile == 19.0
