import numpy as np

from experiments.run_battery_hierarchical_uq import _finite_quantile


def test_twenty_cells_support_ninety_five_percent_trajectory_rank():
    quantile, rank = _finite_quantile(np.arange(20.0), alpha=0.05)
    assert rank == 20
    assert quantile == 19.0


def test_eighteen_cells_are_insufficient_for_finite_ninety_five_percent_rank():
    quantile, rank = _finite_quantile(np.arange(18.0), alpha=0.05)
    assert rank == 19
    assert np.isinf(quantile)
