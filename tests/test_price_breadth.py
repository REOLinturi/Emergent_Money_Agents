import numpy as np
import pytest

from scripts.price_breadth import distribution, episodes, same_people, trial


def test_recovery_is_a_full_return_and_final_trough_is_censored():
    assert episodes([10,8,9,7,10,10,11,9,10])==[(0,3,4),(6,7,None)]
    assert episodes([1,1,1,1])==[]
    with pytest.raises(ValueError):
        episodes([1.,np.nan])


def test_recovery_of_average_is_not_a_recovery_for_everyone():
    everyone = np.array([1.,2.,3.,4.,5.])
    r = same_people(everyone,everyone[::-1])
    assert r["before"]==r["after"]
    assert r["fell20"]==pytest.approx(.4)
    assert r["quintiles"][5]["fell5"]==1.
    assert r["quintiles"][1]["fell5"]==0.


def test_shared_and_isolated_declines_and_phase_changes():
    base = np.full((5,10),10.)
    base[1] = 8.
    base[3,0] = 2.
    data = np.repeat(base,2,axis=0)
    panel = dict(mean=data,shortfall=data*0,fixed=data)
    rows = {k:np.ones(10) for k in (
        "production_total","accepted_trade_volume","accepted_trade_count","stock_total",
        "value_weighted_rare_goods_monetary_share","rare_goods_exchange_media_share",
        "price_average","production_time_value","tce_cost_in_time_total","spoilage_cost_in_time_total")}
    for k in ("production_total","accepted_trade_volume"):
        rows[k][2:4] = .5
    main = trial(panel,rows,start=1,width=2)
    assert main["worst"]["peak"]["end"]==2
    assert main["worst"]["trough"]["end"]==4
    assert main["worst"]["recovery"]["end"]==6
    assert main["counts"][5]==dict(drops=2,recovered=2,broad=1,production_and_trade=1,joint_recovered=1)
    assert main["counts"][20]["drops"]==1
    assert trial(panel,rows,start=1,width=2,offset=1)["blocks"]==4
    with pytest.raises(ValueError):
        trial(panel,rows,start=1,width=2,offset=2)


def test_rotating_ranks_differ_from_lifetime_consumption():
    row = np.arange(1.,11.)
    x = np.stack([row,row,row[::-1],row[::-1]])
    panel = dict(mean=x,fixed=x,shortfall=np.zeros_like(x))
    result = distribution(panel,1,4,2)
    assert result["daily"]==row.tolist()
    assert result["long"]==[5.5]*10
    assert result["long_gini"]==pytest.approx(0.)
    assert result["long_top_share"]==pytest.approx(.1)
    assert result["daily_top_share"]==pytest.approx(10/55)
    assert result["cohorts"][0]["counts"][-1]==1
    assert result["cohorts"][-1]["fell20"]==1.
    assert result["lagged_same_decile"]==0.
    assert result["boundary_ties"]==[0,0]
    with pytest.raises(ValueError):
        distribution(panel,1,4,3)


def test_mark_ties_in_persistently_equal_outcomes():
    x = np.ones((4,20))
    panel = dict(mean=x,fixed=x,shortfall=x*0.)
    result = distribution(panel,1,4,2)
    assert result["boundary_ties"]==[9,9]
    assert result["lagged_same_decile"]==1.
    assert result["cohorts"][9]["counts"][-1]==2
    with pytest.raises(ValueError):
        distribution({key:arr[:,:19] for key,arr in panel.items()},1,4,2)
