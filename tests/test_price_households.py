from types import SimpleNamespace
import numpy as np
import pytest

from scripts.price_households import episode_stats, observed, summarize
from scripts.price_welfare_audit import local_uses
from scripts.price_matched_outcomes import contrast, differences
from scripts.price_private_budgets import coverage, fill_cost, reliance


def test_observed_volume_never_makes_extra_stock_harmful():
    gap = np.arange(0.,10.,.125,dtype=np.float32)
    for speed in [1.,4.]:
        for price in [.125,1.,2.]:
            for seen in [0.,1.5,4.,20.]:
                cost = fill_cost(gap,np.float32(price),np.float32(speed),np.float32(seen))
                assert (np.diff(cost)>=0).all() and (cost<=gap/speed).all()
                assert cost[0]==0.
                np.testing.assert_array_equal(cost, gap/speed-np.minimum(gap,seen)*max(0.,1./speed-price))


def test_matched_effects_are_single_changes_and_seeds_not_events():
    a = dict(seed=2,experimental_policy="a",experimental_window=4)
    b = dict(a,experimental_policy="b")
    assert contrast(a,b)=={"experimental_policy":["a","b"]}
    for mixed in (a,dict(a,seed=3),dict(b,experimental_window=1)):
        with pytest.raises(ValueError):
            contrast(a,mixed)
    base = {2:dict(x=3,risk=.5),5:dict(x=1,risk=.25)}
    change = {5:dict(x=4,risk=.5),2:dict(x=2,risk=None)}
    effects = differences(base,change)
    assert effects["x"]["delta"] == {2:-1,5:3}
    assert effects["x"]["mean_delta"]==1 and effects["x"]["higher"]==1
    assert effects["risk"] is None
    with pytest.raises(ValueError,match="Unpaired"):
        differences(base,{2:change[2]})


def test_local_uses_are_nondecreasing_even_at_resale_threshold():
    x = np.arange(100,dtype=np.float32)/4
    observed = local_uses(x,2.,1.,10.,3.,.8)
    np.testing.assert_array_equal(observed,3*np.minimum(x,2.))
    # Do not pay for the same lot twice. No observed sales means self-use only.
    np.testing.assert_array_equal(local_uses(x,3.,.75,0.,10.,.8),.75*np.minimum(x,3.))
    assert np.all(np.diff(observed)>=0)


def test_persistence_never_joins_disjoint_windows():
    flags = np.array([[1,0,1],[1,1,1],[0,1,1],[1,0,0]],bool)
    stats = episode_stats(flags)
    assert (stats["episodes"], stats["affected"], stats["count"]) == (4,3,8)
    assert (stats["left_edge"], stats["right_edge"]) == (2,1)
    assert stats["longest"] == 3 and stats["streak_3"] == 1
    assert (stats["continuations"], stats["at_risk"]) == (4,7)
    assert episode_stats(flags[:2])["streak_3"] == episode_stats(flags[2:])["streak_3"] == 0
    assert episode_stats(flags[:1])["at_risk"] == 0


def test_actual_needs_use_the_threshold_and_old_weights():
    cfg = SimpleNamespace(basic_round_elastic=True,legacy_extra_demand_round=False,small_needs_increase=1.05)
    elastic = np.array([3,1],np.float32)
    state = SimpleNamespace(base_need=np.full((5,2),2.,np.float32),
                            market=SimpleNamespace(previous_elastic_need=elastic),
                            needs_level=np.array([1.04,1.05,2,2,3],np.float32),
                            need=np.zeros((5,2),np.float32),period_failure=np.zeros(5,bool))
    state.need[2,1] = 1.5
    with pytest.raises(AssertionError):
        observed(cfg,state,elastic[::-1])
    row = observed(cfg,state,elastic)
    assert row["mean"][0] == 1 and row["pre_threshold"].sum() == 1
    assert row["mean"][1] == pytest.approx(1.05)
    assert row["mean"][2] == 1.625 and row["fixed"][2] == .75
    state.period_failure[:] = True
    stats = summarize([row]*3)
    assert stats["below_any_and_above_total"] == 3
    assert stats["failure"]["count"] == 0
    assert stats["shortfall"]["count"] == stats["below_baseline"]["count"] == 3
    assert stats["shortfall"]["streak_3"] == 1
    assert stats["gap_depth_sum"] == pytest.approx(3*1.5/8)
    assert stats["position"][2]["shortfall"] == 1
    assert stats["deep_cuts"] == stats["actual_drops"] == 0

def test_price_panel_journal_matches_retry_and_spans_checkpoint(tmp_path):
    from scripts.price_household_panel import checkpoints, save_block, read_panel, outcomes, Collector
    assert checkpoints(0) == []
    assert checkpoints(50) == [25,40,50]
    v = np.ones(5)
    row = dict(mean=v, fixed=v, target=v, shortfall=v*0,
               pre_threshold=v<0, failed=v<0)
    miss = dict(row, shortfall=np.array([.15,0,0,0,0]))
    save_block(tmp_path,1,25,[row]*24+[miss])
    save_block(tmp_path,1,25,[row]*24+[miss])
    with pytest.raises(ValueError,match="Different panel"):
        save_block(tmp_path,1,25,[row]*25)
    collector = Collector(tmp_path,25)
    collector.rows.extend([miss,miss]+[row]*13)
    collector.publish(40)
    data = read_panel(tmp_path,collector.hashes,40,5)
    stats = outcomes(data,1,40)
    assert stats["shortfall"]["longest"] == 3 and stats["living_gini"] == pytest.approx(0)
    assert stats["shortfall"]["episodes"] == 1
    assert outcomes(data,2,40)["previous_level_not_met"] == 0
    with pytest.raises(ValueError,match="hash"):
        read_panel(tmp_path,{},40,5)


def test_shadow_uses_one_small_proposed_basket_and_a_time_reserve():
    from scripts.price_private_budgets import budgets
    f = np.float32
    c = SimpleNamespace(cycle_time_budget=20.,goods=2,max_needs_increase=1.5,
        small_needs_increase=1.05,max_needs_reduction=.70,small_needs_reduction=.95,
        activity_discount=.8,lifestyle_promotion_threshold=1.05)
    # A and B cost one unit each at home. Already own A=91, B=0.
    # The current basket is (100,10); increasing by 5% makes it (100,15.5).
    # If all of A must also be replaced, the larger target is not affordable.
    a = np.ones((1,2),dtype=f)
    s = dict(needs_level=np.array([1.],f),stock=np.array([[91.,0.]]),
             efficiency=a,purchase_price=a.copy(),sales_price=a.copy(),recent_purchases=a*0,
             purchased_last_period=a*0,recent_sales=a*0,period_time_debt=np.zeros(1,f),
             period_failure=np.zeros(1,bool))
    base,elastic = np.array([[100,10]],f),np.array([0.,110.],f)
    flags = budgets(c,s,base,elastic)
    assert flags["small_own"][1].item()==pytest.approx(-4.5/20,abs=1.e-6)
    assert flags["ready"][1].item()==pytest.approx(-54/20)
    s["stock"][0,0] = 100.
    # A spare 4.5 exceeds 5% of the time budget but not 5% of 110.
    flags = budgets(c,s,base,elastic)
    assert flags["small_own"][0].item()==1.
    assert flags["small_own_time"][0].item()==pytest.approx(1.05)
    s["stock"][0,1] = 100.
    assert budgets(c,s,base,elastic)["small_own_time"][0].item()==pytest.approx(1.05)
    # Even fully stocked, a failed interval still raises the old warning.
    s["period_failure"][0] = True
    assert budgets(c,s,base,elastic)["small_own_time"][0].item()==1.
    s["period_failure"][0] = False
    s["stock"][0,1] = 0.
    s["stock"][0,0] = 91.
    s["purchase_price"][0,1] = .25
    s["recent_purchases"][0,1] = 50.
    r = reliance(budgets(c,s,base,elastic),np.array([False]))
    assert r["unfunded_to_funded"]==r["higher"]==r["time_saved"]==1
    assert r["total_saving"]==pytest.approx(.375)
    assert r["higher_with_actual_miss"]==0
    s["recent_purchases"][0,1] = 10.
    r = reliance(budgets(c,s,base,elastic),np.array([True]))
    assert r["time_saved"]==1 and r["higher"]==0
    assert coverage(c,s,base,elastic)["applicable"]==1
    s["stock"][:] = 1.e6
    s["needs_level"][:] = 25.
    result = coverage(c,s,base,elastic)
    assert result["discount"]==1 and result["applicable"]==0
    assert result["usual_full_halt"]==result["repeat_full_halt"]==1
    assert result["above_20"]==1
