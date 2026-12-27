from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from scripts import run_assortment_pause as middle


def test_only_private_budget_changes():
    c = middle.matched(2129)
    assert c.experimental_surplus_rule == "pause"
    assert c.goods == c.supply_candidates == c.demand_candidates == 100
    assert (c.population, c.acquaintances, c.active_acquaintances) == (10000, 100, 100)
    with pytest.raises(ValueError, match="seed"):
        middle.matched(2009)
    with patch.object(middle, "scaled_config", side_effect=[c, replace(
            c, experimental_surplus_rule="buffer", active_acquaintances=99)]):
        with pytest.raises(ValueError, match="budget"):
            middle.matched(2129)


def test_promotion_and_failed_personal_budgets_are_not_paused():
    cfg = middle.matched(2129)
    levels = np.array([4, 25, 25, 25, 25], dtype="f4")
    base = np.tile(cfg.base_need_vector(), (len(levels), 1)).astype("f4")
    pre = dict(needs_level=levels, stock=base.astype(float)*40,
               period_time_debt=np.zeros_like(levels), period_failure=np.arange(5)==2,
               recent_purchases=np.zeros_like(base), efficiency=np.ones_like(base),
               purchase_price=np.ones_like(base))
    pre["period_time_debt"][3] = -2 * cfg.cycle_time_budget
    pre["stock"][4] = 0.
    trades = np.empty(0, dtype=[(k,"i4") for k in ("actor","peer","x","y")] +
                      [(k,"f8") for k in ("x_gross","x_net","y_gross","y_net")])
    v = middle.pause_vote(cfg,pre,base,base[0],trades)
    np.testing.assert_array_equal(v["actual"],np.array([4.2,25,17.5,1,17.5],dtype="f4"))
    assert v["a"][1] < v["p"][1] < v["v"][1]
    with pytest.raises(ValueError, match="middle"):
        middle.pause_vote(replace(cfg,experimental_surplus_rule="stocked"),pre,base,base[0],trades)


def test_middle_arm_rejects_an_early_or_incomplete_commit(tmp_path):
    for stop in (25, 40, 499, 525):
        with pytest.raises(ValueError, match="restart"):
            middle.trial(tmp_path, tmp_path, 2131, stop)
    assert not list(tmp_path.iterdir())
