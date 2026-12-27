from types import SimpleNamespace

import numpy as np
import pytest

from scripts.price_assortment_fills import audit_fills, summarize
from scripts.price_supplier_focus import F, choose, CATEGORIES, verify_made


def replay(start=6.75, cash=33000., small=2., initial=0.):
    c = SimpleNamespace(switch_time=1., price_hike=1., stock_limit_multiplier=10.,
                        cycle_time_budget=33000., initial_efficiency=1.)
    a = lambda x,y: np.array([[x,y]],F)
    pre = dict(stock_limit=a(2**25+8,1e8),efficiency=a(1024,small),sales_price=a(2.,2.))
    plan = dict(own=a(initial,0.),before=np.array([[start,0.]]),
                purchases=a(1,1),cash=np.array([cash],F))
    r = choose(c,pre,a(1,1),a(1,1),plan)
    old = r["exact"].copy()
    log,part = audit_fills(c,pre,plan,r,462)
    return c,plan,r,old,log,part


def test_second_fill_reduces_later_production_and_charges_setup():
    c,p,r,old,log,part = replay()
    assert len(log) == 1 and not part
    row = log[0]
    assert row["batches"][0]["space"] == 1.25
    assert row["batches"][0]["good"] == 0
    assert row["other"] == [dict(good=1,before=462.,after=459.99755859375)]
    np.testing.assert_array_equal(r["exact"],[[2**25,459.99755859375]])
    np.testing.assert_array_equal(r["tag"],[[CATEGORIES.index(n) for n in ("limited_space","limited_time")]])
    d = summarize(log,1)
    assert d["affected"] == d["repeats"] == d["setup"] == d["people"] == d["other_changed"] == 1
    s = SimpleNamespace(talent_mask=np.ones((1,2)),produced_this_period=old,time_remaining=np.array([0.]))
    with pytest.raises(AssertionError):
        verify_made(s,p,r,c)
    s.produced_this_period = r["exact"]
    verify_made(s,p,r,c)


@pytest.mark.parametrize("start,cash", [(7.,33000.),(5.5,33000.), (6.75,32769.5), (6.75,40.)])
def test_one_exact_overshoot_or_no_time_is_not_a_refill(start,cash):
    c,p,r,old,log,part = replay(start,cash)
    assert not log and not part
    assert summarize(log,1)["max_gap"] == 0.
    np.testing.assert_array_equal(r["exact"],old)


def test_second_setup_can_prevent_next_product_entirely():
    _,_,r,old,log,_ = replay(cash=32770.)
    assert log[0]["other"][0]["after"] == 0.
    assert old[0,1] == 2.
    assert r["remaining"][0] < 0.
    assert r["tag"][0,1] == CATEGORIES.index("lost_priority")


def test_two_filled_shelves_can_both_need_a_second_batch():
    c = SimpleNamespace(switch_time=1.,price_hike=1.,stock_limit_multiplier=1.)
    base = np.ones((1,2),F)
    pre = dict(stock_limit=base*(2.**25+8),efficiency=base*1024,sales_price=base)
    plan = dict(before=np.full((1,2),6.75),cash=np.array([70000.],F),purchases=base,own=base*0)
    r = choose(c,pre,base,base,plan)
    log,part = audit_fills(c,pre,plan,r,123)
    assert [b["good"] for b in log[0]["batches"]] == [1,0]
    assert summarize(log,1)["setup"] == 2
    assert r["remaining"][0] < 4460.
