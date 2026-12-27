import numpy as np
from scripts.price_work_allocation import by_group, classify, prior_groups, ratios
from scripts.price_welfare_audit import opening, prepare
from scripts.run_price_trials import configuration
from scripts.mature_capture import as_trades
from dataclasses import replace
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module
import pytest


def test_limits_are_exclusive_and_use_the_correct_stock_boundary():
    stock = np.zeros((5,2))
    talent = np.ones_like(stock,dtype=bool)
    talent[0,:] = False
    ask = np.ones_like(stock,dtype=np.float32)
    rates = ask.copy()
    ask[2] = .5
    output = stock.copy()
    output[1] = 4.
    limits = ask*4
    limits[4] = 1.
    labels,opportunities = classify(talent,ask,rates,stock,limits,output)
    assert np.flatnonzero(labels["no_capacity"]).tolist()==[1,4]
    assert np.flatnonzero(labels["not_profitable"]).tolist()==[2]
    assert np.flatnonzero(labels["no_talent"]).tolist()==[0]
    assert np.flatnonzero(labels["still_viable"]).tolist()==[3]
    assert np.flatnonzero(opportunities.any(axis=1)).tolist()==[1,3]


@pytest.mark.parametrize("arm",["retail","baseline","ready"])
def test_observed_allocation_has_no_impossible_specialist_time(arm,monkeypatch):
    from scripts.price_work_allocation import diagnose
    if not getattr(_load_native_search_module(),"CONSUMPTION_RULE_ABI",0):
        pytest.skip("Needs the consumption experiment")
    c = replace(configuration(2111,arm),population=100,goods=10,
                acquaintances=30,active_acquaintances=30,demand_candidates=10,supply_candidates=10)
    monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","optimized")
    monkeypatch.setenv("EM_PRICE_LIVE","1")
    e = SimulationEngine.create(c)
    e._inventory_choice_stride = 1_000_000
    for _ in range(60):
        s = e.state
        old = opening(s)
        weights = s.market.elastic_need.copy()
        e.step()
        t = as_trades(e)
        level,_ = prepare(c,old,s.base_need,weights,t)
        np.testing.assert_array_equal(level,s.needs_level)
        target = s.base_need+(level[:,None]-np.float32(1))*weights
        off = level<np.float32(c.small_needs_increase)
        target[off] = s.base_need[off]
        detail = {}
        row = diagnose(c,old,target,s,t,sample=detail)
        group,ties = prior_groups(np.ones((20,100)))
        assert ties==[True,True]
        values = by_group(group,c.cycle_time_budget,detail)
        for k in ("own","trained","fallback","units"):
            overall = sum(len(idx)*values[name][k] for name,idx in group.items())/100.
            assert overall==pytest.approx(row[k]/row["total"],abs=1.e-6)
        assert np.min(detail["covered_by_trade"])>=-1.e-6
        assert np.all(detail["gap_time"]>=detail["covered_by_trade"]-1.e-6)
        assert not row["viable_after_with_fallback"]
        partitions = ratios(row)
        assert sum(partitions[k] for k in ("own","trained","fallback"))<=1.00001
        if row["fallback"]:
            assert sum(partitions[k] for k in
                ("no_capacity","not_profitable","no_talent","still_viable"))==pytest.approx(1)


def test_group_identity_comes_from_prior_consumption():
    history = np.tile(np.arange(20.,0.,-1.),(20,1))
    history[-1] = 0.
    group,ties = prior_groups(history)
    assert ties==[False,False]
    assert set(group["top"].tolist())=={0,1}
    assert set(group["bottom"].tolist())=={18,19}
    assert len(group["middle"])==16
    with pytest.raises(ValueError):
        prior_groups(history[-1:])
