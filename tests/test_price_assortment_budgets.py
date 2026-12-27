from types import SimpleNamespace

import numpy as np
import pytest

from scripts.price_assortment_budgets import choices, shadow, aggregate

F = np.float32
TRADE = [('actor','i4'),('peer','i4'),('x','i4'),('y','i4'),('x_gross','f8'),('x_net','f8'),
         ('y_gross','f8'),('y_net','f8')]


def config(rule):
    return SimpleNamespace(cycle_time_budget=20,small_needs_reduction=.95,max_needs_reduction=.7,
                           lifestyle_promotion_threshold=1.05,max_needs_increase=1.5,
                           small_needs_increase=1.05,goods=2,activity_discount=.8,
                           experimental_surplus_rule=rule)


def panel(quantity,price=1,level=22.):
    u = np.ones(10,dtype=F)
    base = np.full((10,2),10.,dtype=F)
    stock = np.zeros_like(base,dtype=float)+quantity
    p = dict(stock=stock,needs_level=u*F(level),purchase_price=u[:,None]*F(price)*np.ones_like(base),
             period_failure=u==0,period_time_debt=u*0,recent_purchases=base*F(200.),
             efficiency=np.ones_like(base))
    return p,base,base[0].copy()


def test_nominal_replacement_blocks_raise_despite_full_stock():
    p,base,elastic = panel(300.)
    d = shadow(config("buffer"),p,base,elastic,np.array([],dtype=TRADE))
    np.testing.assert_array_equal(d["a"],F(22)*F(.95))
    np.testing.assert_array_equal(d["p"],F(22))
    np.testing.assert_array_equal(d["v"],F(22)*F(1.05))
    r = aggregate([d,d])
    assert r["turns"]==20 and r["individuals"]["effective_block"]["always"]==10
    for group in r["groups"].values():
        assert group["extra_with_T"]==1 and group["hold_to_up"]==1
        assert group["effective_block"]==1 and group["stocked_block"]==1
        assert group["cut_to_hold"]==1
    assert r["counts"]["actual_up_not_funded"]==0


def test_not_a_numeric_cap_on_living_standard_or_a_universal_price():
    p,base,elastic = panel(300.,.5)
    d = shadow(config("buffer"),p,base,elastic,np.array([],dtype=TRADE))
    assert np.all(d["a"]>22.)
    np.testing.assert_array_equal(d["replacement"],11.)
    p["recent_purchases"][0,:] = 0.
    d = shadow(config("buffer"),p,base,elastic,np.array([],dtype=TRADE))
    assert d["blocked"][0] and d["a"][0]<22.
    assert not d["blocked"][1] and d["a"][1]>22.


def test_previous_miss_and_prior_debt_beat_full_coverage():
    p,base,elastic = panel(300.,level=5.)
    p["period_failure"][3]=True
    p["period_time_debt"][6]=-21.
    d = shadow(config("stocked"),p,base,elastic,np.array([],dtype=TRADE))
    assert d["v"][0]>5. and d["v"][3]==F(3.5) and d["v"][6]==1.
    assert d["actual"][6]==1.
    assert aggregate([d])["counts"]["actual_cut_after_failure"]==1


def test_same_transaction_only_changes_peer_opening_before_own_turn():
    p,base,elastic = panel([100.,1.],level=2.)
    t = np.array([(1,3,0,1,25.,20.,30.,24.),(5,2,0,1,25.,20.,30.,24.)],dtype=TRADE)
    d = shadow(config("stocked"),p,base,elastic,t)
    assert d["v"][3] > 2. and d["v"][2]==2.
    assert d["padded"][3] and not d["padded"][2]
    assert p["stock"][3,1]==1.
    with pytest.raises(ValueError):
        shadow(config("stocked"),p,base,elastic,t[::-1])


def test_time_gate_exact_equality_and_neighbors():
    x = np.ones(3,dtype=F)
    # A saturated T, one round below, exactly on, and one above the R/T threshold.
    d = choices(config("buffer"),10*x,x*0.,x==0.,F([380,400,420]),x*20,x*20,x*20)
    np.testing.assert_array_equal(d["blocked"],[False,True,True])
    assert d["a"][0]>10. and np.all(d["a"][1:]<10.)


def test_padded_reserve_can_require_more_than_time_buffer():
    x = np.ones(2,dtype=F)
    d = choices(config("buffer"),4*x,0*x,x==0.,x*40,x*3,x*20,x*-1)
    assert np.all(d["p"]>4) and np.all(d["v"]==4)
    with pytest.raises(ValueError):
        aggregate([])
