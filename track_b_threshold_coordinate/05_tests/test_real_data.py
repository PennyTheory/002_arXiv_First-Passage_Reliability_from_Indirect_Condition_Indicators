from types import SimpleNamespace

import pytest

from threshold_reliability.real_experiments import _km


def test_event_cell_leaves_product_limit_risk_set_after_event():
    cells = [
        SimpleNamespace(event_cycle=2.0, censor_cycle=5.0),
        SimpleNamespace(event_cycle=None, censor_cycle=5.0),
    ]

    curve = _km(cells, confidence=0.95)

    at_risk = {row["horizon"]: row["at_risk"] for row in curve}
    survival = {row["horizon"]: row["survival"] for row in curve}
    assert at_risk[2.0] == 2
    assert at_risk[5.0] == 1
    assert survival[2.0] == pytest.approx(0.5)
