from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts import run_price_grid as run
from scripts.price_grid_analysis import DIMENSIONS, design, compare


def test_only_eight_missing_fields_are_authorized():
    runs=Path("runs")
    target=Path("other")
    folders=set()
    full=0
    for s in run.SEEDS:
        for n,m in DIMENSIONS:
            for k in run.RULE:
                location=run.source(runs,target,n,m,k,s)
                folders.add(location)
                assert (target in location.parents) == ((n,m,k) in run.NEW)
                full += target in location.parents
                c=run.config(n,m,k,s)
                assert (c.population,c.goods,c.acquaintances,c.active_acquaintances)==(n,m,100,100)
                assert c.demand_candidates==c.supply_candidates==m
                assert c.experimental_surplus_rule==run.POLICIES[k]
                assert c.cycle_time_budget==(9455 if m==30 else 338350)
    assert len(folders)==24
    assert full==8


def test_no_extra_size_or_extra_trial():
    with pytest.raises(ValueError):
        run.config(10000,34,"V",2129)
    with pytest.raises(ValueError):
        run.config(3000,100,"V",2039)
    with pytest.raises(ValueError):
        run.trial(None,None,2129,(3000,30,"A"),run.PILOT,{})
    with pytest.raises(ValueError):
        run.trial(None,None,2129,run.NEW[0],250,{})


def test_fail_if_implementation_changes_more_than_size_and_policy(monkeypatch):
    prior=run.scaled_config
    def changed(*a):
        c=prior(*a)
        if c.goods==100:
            return replace(c,active_acquaintances=30)
        return c
    monkeypatch.setattr(run,"scaled_config",changed)
    with pytest.raises(ValueError,match="Unmatched price"):
        run.config(3000,100,"P",2131)


def test_signed_interaction_is_the_same_in_either_order():
    result=design(dict(zip(DIMENSIONS, (3., 12., 5., 8.))))
    assert result==dict(pop_at_30=9.,pop_at_100=3.,goods_at_3k=2.,
                        goods_at_10k=-4.,interaction=-6.)
    estimates={k:dict(A=i, P=i+1., V=2.*i) for k,i in zip(DIMENSIONS,(3.,12.,5.,8.))}
    rows={r["effect"]:r for r in compare(estimates)}
    assert rows["AP"]["large30"]==1.
    assert rows["AP"]["interaction"]==0.
    assert rows["PV"]["interaction"]==-6.
    for field in result:
        assert rows["AP"][field]+rows["PV"][field]==rows["AV"][field]


def test_empty_combination_or_infinite_entry_is_not_zero():
    with pytest.raises(ValueError):
        design({sz:0. for sz in DIMENSIONS[1:]})
    with pytest.raises(ValueError):
        design({sz:np.nan for sz in DIMENSIONS})
    with pytest.raises(ValueError):
        list(compare({sz:{"A":1.,"V":1.} for sz in DIMENSIONS}))


@pytest.mark.parametrize("arm",["A","P","V"])
def test_minimal_replicated_decision_is_checked_for_each_arm(arm):
    n=2
    vote=dict(level=np.ones(n),next_level=np.ones(n),covered=np.ones(n,bool),
              ceiling=np.zeros(n,bool),stocked=np.ones(n,bool),expense=np.zeros(n),
              blocked=np.zeros(n,bool),replacement=np.ones(n),
              step_50_margin_50=np.zeros(n,bool),padded=np.zeros(n,bool))
    account={k:np.ones(n) for k in run.FIELDS}
    data=run.validate_late([vote]*50,[account]*50,arm)
    assert data["decisions"]["samples"]["all"]["turns"]==100
    with pytest.raises(ValueError):
        run.validate_late([vote]*49,[account]*50,arm)
    vote["padded" if arm=="V" else "step_50_margin_50"][:]=True
    with pytest.raises(ValueError):
        run.validate_late([vote]*50,[account]*50,arm)


def test_gate_rejects_lost_production_archive(tmp_path):
    with pytest.raises(FileNotFoundError):
        run.verify_existing(tmp_path,tmp_path/"new","irrelevant")
