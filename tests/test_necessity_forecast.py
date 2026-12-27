from types import SimpleNamespace

import numpy as np
import pytest

from scripts.necessity_capture import describe, signals, observe
from scripts.necessity_forecast import best_one, predictors, TARGETS
from scripts.necessity_wallet import wallet
from scripts.necessity_lags import BANDS, compare_dates
from scripts.analyze_positions import AGENTS, GOODS, SIZE
from scripts.mature_capture import TRADE


def example():
    t = np.zeros(3, dtype=TRADE)
    t["actor"], t["peer"] = [1,2,1], [2,1,3]
    t["x"], t["y"] = [8,2,7], [2,8,2]
    t["inventory"] = [False,False,True]
    for k in ("x_net", "y_net", "x_gross", "y_gross"):
        t[k] = 2.
    return t


def test_history_counts_both_sides_but_only_own_critical_consumption():
    t = example()
    day = describe(t,np.array([True,False]))
    empty = describe(t[:0],np.zeros(0,bool))
    init = dict(free=np.zeros(SIZE), need=np.ones(SIZE), ask=np.ones(SIZE), role=np.zeros(SIZE))
    init["free"][[GOODS+2,2*GOODS+8]] = 5
    past = [day]+[empty]*4
    h = signals(past,init)
    assert h["count"].tolist() == [3,2]
    assert h["paid"].tolist() == [1,1]
    assert h["critical"].tolist() == [1,0]
    assert h["breadth"].tolist() == [2,1]
    with pytest.raises(ValueError):
        signals(past[1:],init)
    with pytest.raises(ValueError):
        describe(t, np.ones(3,bool))


def test_opening_position_and_first_contact_cannot_reuse_same_day():
    t = example()
    r = {k:t[c][:2] for k,c in (("actor","actor"), ("peer","peer"), ("x","x"),
                                  ("y","y"), ("q","x_net"), ("gross","y_gross"))}
    r.update(removed=np.array([2., 2.]), good_best=np.zeros(2), lot_best=np.zeros(2),
             time=np.array([3., 1.]), spare=np.array([0., 1.]))
    pairs = np.zeros(AGENTS**2, np.int8)
    flags = {k:np.zeros(SIZE,bool) for k in (*TARGETS,"use")}
    engine = SimpleNamespace(_payment_tags=[0,0,1,0])
    observe(engine,t,r,6,pairs,flags,np.full(SIZE,2.))
    assert flags["none"].sum() == 2
    assert flags["stranger_none"].sum() == 1 and flags["stranger_none"][GOODS+2]
    assert flags["tight"].sum() == 1
    with pytest.raises(ValueError):
        observe(engine,t,r,6,pairs,flags,np.ones(SIZE))


def test_one_choice_per_agent_splits_ties():
    ids = np.array([3,3,3,4,4])
    score = np.array([2.,2.,1.,3.,1.])
    y = np.array([False,True,True,True,False])
    assert best_one(ids,score,y) == (2,1.5)
    assert best_one(ids[::-1],score[::-1],y[::-1]) == (2,1.5)


def test_only_history_changes_prediction_design():
    d = {k:np.array([2,2]) for k in ("key","paid","count","contacts","breadth","value",
                                      "cover","gross","role")}
    d.update(key=np.array([0,17]), none=np.array([True,False]), critical=np.array([1,0]))
    for model in ("count", "count_paid", "local"):
        a,b = predictors(d,model)
        np.testing.assert_array_equal(a,b)
        assert np.any(np.diff(predictors(d,model+"_critical"),axis=0))
    before = predictors(d,"local_critical")
    d["none"] = ~d["none"]
    np.testing.assert_array_equal(before,predictors(d,"local_critical"))


def test_wallet_does_not_mix_people_or_dates():
    d = dict(key=np.array([0,2,GOODS,0]), cycle=np.array([400,400,400,401]))
    d.update({k:np.array([0,1,2,3]) for k in ("value","paid","count","critical")})
    z = wallet(d)
    assert z["total_critical"].tolist() == [1,1,2,3]
    assert z["available"].tolist() == [2,2,1,1]


def test_same_agent_comparison_separates_overlapping_windows():
    assert max(BANDS["adjacent"]) == 7
    assert min(BANDS["apart"]) == 5+3
    d = dict(key=np.zeros(3,int), cycle=np.array([380,383,388]), paid=np.ones(3,int),
             critical=np.array([0,1,1]), count=np.full(3,3), cover=np.full(3,2.), role=np.zeros(3))
    d.update({k:np.array([True,False,True]) for k in (*TARGETS,"use")})
    for lag in (3,8):
        result = {}
        compare_dates(d,lag,result)
        r = result["rare"]["main"]
        assert r["n"] == r["none_minus"] == 1
        assert r["none_plus"] == int(lag == 8)
