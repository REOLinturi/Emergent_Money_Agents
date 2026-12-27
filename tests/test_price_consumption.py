from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields
from emergent_money.cli import main
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module, _run_native_cycle
from emergent_money.long_run import save_checkpoint, load_checkpoint
from scripts.mature_capture import as_trades
from scripts.price_material_audit import allocation, audit, flows, summarize
from scripts.price_welfare_audit import opening, prepare
from scripts.run_price_trials import configuration
from scripts.trace_inventory_circulation import TRADE


def test_material_flows_keep_both_sides_and_use_order():
    # 0 directly consumes x0; 1 gets y1 before its turn, then trades with 2.
    t = np.zeros(2,dtype=TRADE)
    for k,vals in dict(actor=[0,1],peer=[1,2],x=[0,1],y=[1,0],
                       x_gross=[2.,4.],x_net=[1.8,3.8],y_gross=[4.,1.],y_net=[3.5,0.9]).items():
        t[k] = vals
    initial = np.full((3,2),10.,dtype=float)
    delta,pre = flows(initial,t)
    np.testing.assert_array_equal(pre, [[10.,10.],[8.,13.5],[10.9,6.]])
    np.testing.assert_allclose(delta, [[1.8,-4.],[-3.,7.3],[0.9,-4.]])
    np.testing.assert_allclose(delta.sum(axis=0),[-.3,-.7])
    with pytest.raises(ValueError,match="serial"):
        flows(initial,t[::-1])


def test_time_is_limited_and_essentials_not_duplicated():
    base = np.array([[2,4,5],[2,4,5]],np.float32)
    left = np.array([[1,12,4],[0,2,4]],np.float32)
    speed = np.array([[1,2,4],[1,1,1]],np.float32)
    target = np.array([[4,12,10],[4,12,10]],np.float32)
    produce,basic,bt,short,spent = allocation(left,base,target,speed,5.,True)
    np.testing.assert_array_equal(basic, [[0,4,0],[0,0,0]])
    np.testing.assert_array_equal(bt, [2,0])
    np.testing.assert_array_equal(short,[True,True])
    np.testing.assert_allclose(spent,[5,5])
    np.testing.assert_allclose(produce,[[.5,8,2],[0,5/3,10/3]])
    produce,*_ = allocation(left,base,target,speed,5.,False)
    np.testing.assert_allclose(produce[0],left[0]*5/8)
    produce,*_ = allocation(left,base,target,speed,1.,True)
    np.testing.assert_array_equal(produce[0],[0,2,0])


def test_policy_is_explicit_and_never_ignored():
    c = configuration(2111,"retail")
    with pytest.raises(ValueError,match="Invalid experimental"):
        replace(c,experimental_consumption_rule="skip")
    with pytest.raises(ValueError,match="complete price"):
        replace(c,experimental_consumption_rule="baseline",experimental_complete_price_observations=False)
    with pytest.raises(ValueError,match="elastic demand"):
        replace(c,experimental_consumption_rule="baseline",basic_round_elastic=False)
    with pytest.raises(ValueError,match="separately"):
        replace(c,experimental_surplus_rule="passive",experimental_retail_replacement_floor=True)
    with pytest.raises(ValueError,match="discount"):
        replace(c,experimental_surplus_rule="working",activity_discount=1.)
    with pytest.raises(ValueError,match="baseline-first"):
        replace(c,experimental_surplus_rule="prudent")
    with pytest.raises(ValueError,match="discount"):
        replace(small("turnover"),activity_discount=1.)
    with pytest.raises(RuntimeError,match="Private basket"):
        _run_native_cycle(SimpleNamespace(), SimulationEngine.create(small("modest")))
    with pytest.raises(RuntimeError,match="basket buffer"):
        _run_native_cycle(SimpleNamespace(PROPOSAL_ABI=1), SimulationEngine.create(small("staged")))
    with pytest.raises(ValueError,match="large increase"):
        replace(small("staged"),max_needs_increase=1.01)
    with pytest.raises(SystemExit):
        main(["--resume-from","old","--experimental-consumption-rule","residual"])
    with pytest.raises(SystemExit):
        main(["--experimental-consumption-rule","residual"])
    for arm in ["residual","working"]:
        with pytest.raises(RuntimeError,match="Consumption trial"):
            _run_native_cycle(SimpleNamespace(), SimulationEngine.create(small(arm)))


def small(arm):
    return replace(configuration(2111,arm),population=64,goods=10,acquaintances=30,
                   active_acquaintances=30,demand_candidates=10,supply_candidates=10)


def test_archived_material_sample_preserves_opening_and_checks_journal(tmp_path,monkeypatch):
    import json
    from scripts import price_material_audit as material
    from emergent_money.long_run import _metrics_payload
    if not getattr(_load_native_search_module(),"CONSUMPTION_RULE_ABI",0):
        pytest.skip("Needs the consumption experiment build")
    c = small("working")
    monkeypatch.setattr(material,"configuration",lambda seed,arm:c)
    monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","optimized")
    monkeypatch.setenv("EM_PRICE_LIVE","1")
    d = tmp_path/"2111_working"
    e = SimulationEngine.create(c)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    metrics = [json.dumps(_metrics_payload(e.step(),e))]
    prices = [json.dumps(material.decision_hashes(e,as_trades(e)))]
    save_checkpoint(e,d/"state_1")
    for _ in range(10):
        metrics.append(json.dumps(_metrics_payload(e.step(),e)))
        prices.append(json.dumps(material.decision_hashes(e,as_trades(e))))
    def publish():
        manifest = {}
        for key,rows in [("metrics",metrics),("prices",prices)]:
            path = d/f"{key}.jsonl"
            path.write_text("\n".join(rows)+"\n",encoding="utf-8")
            manifest[key+"_sha256"] = material.digest(path)
        (d/"verified.json").write_text(json.dumps(manifest),encoding="utf-8")
    publish()
    rows = material.sample(tmp_path,2111,"working",1)
    assert len(rows)==10 and all("deficit_cells" in r for r in rows)
    prices[-1] = json.dumps(dict(json.loads(prices[-1]),published_0=-1))
    publish()
    with pytest.raises(ValueError,match="Non-replicated decisions"):
        material.sample(tmp_path,2111,"working",1)


@pytest.mark.parametrize("arm",["retail","residual","baseline","ready","working","gradual","gradual-working",
                                "modest","split","prudent","steady","self-funded","turnover",
                                "cover","buffer","pause","staged","stocked"])
def test_material_outcomes_and_price_replay(arm,tmp_path,monkeypatch):
    from emergent_money.config import BUFFER_RULES, PROPOSAL_RULES
    if arm in BUFFER_RULES and not getattr(_load_native_search_module(),"BUFFER_ABI",0):
        pytest.skip("Needs the buffer build")
    if arm in PROPOSAL_RULES and not getattr(_load_native_search_module(),"PROPOSAL_ABI",0):
        pytest.skip("Needs the private proposal build")
    if not getattr(_load_native_search_module(),"CONSUMPTION_RULE_ABI",0):
        pytest.skip("Needs the consumption experiment build")
    c = small(arm)
    e = SimulationEngine.create(c)
    reference = SimulationEngine.create(c)
    obs = []
    for i in range(50):
        if i==33:
            save_checkpoint(e,tmp_path)
            e = load_checkpoint(tmp_path)
            assert e.config==c
        e._inventory_choice_stride = 1_000_000
        old = opening(e.state)
        elasticity = e.state.market.elastic_need.copy()
        monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","optimized")
        monkeypatch.setenv("EM_PRICE_LIVE","1")
        m = e.step()
        t = as_trades(e)
        obs.append(audit(c,old["stock"],old["efficiency"],e.state,t))
        levels,_ = prepare(c,old,e.state.base_need,elasticity,t)
        np.testing.assert_array_equal(levels,e.state.needs_level)
        monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","reference")
        assert reference.step()==m
        for (k,a),(h,b) in zip(array_fields(reference.state),array_fields(e.state),strict=True):
            assert k==h
            np.testing.assert_array_equal(a,b,err_msg=k)
    checks = summarize(obs)
    assert checks["people"]==50*64
    assert checks["sub_lots"] > 0
    assert checks["max_balance_share"]<=1
    if arm!="retail":
        assert checks["max_unfunded"]<.001
    if arm not in ("residual","retail"):
        assert not checks["unmet_base"]
    if arm.startswith("gradual") or (arm in PROPOSAL_RULES and arm!="staged"):
        assert max(e.state.needs_level)<=1.05**50+1e-4


def test_outcome_cards_and_reporting_use_the_actual_demand_vintage(tmp_path):
    from emergent_money.analytics import compute_inequality_snapshot
    from emergent_money.consumption_metrics import dashboard_outcomes, actual_basket
    from emergent_money.dashboard import ArtifactDashboardController
    from scripts.price_households import observed

    e = SimulationEngine.create(small("baseline"))
    assert not dashboard_outcomes(e)

    e.cycle = 7
    s = e.state
    s.needs_level.fill(1.04)
    s.needs_level[:3] = [1.,1.05,2.]
    s.market.previous_elastic_need[:] = s.base_need[0,::-1]
    s.market.elastic_need[:] = s.base_need[0]
    s.need.fill(0.)
    target,_ = actual_basket(s,e.backend,e.config)
    np.testing.assert_array_equal(target[3:],s.base_need[3:])
    assert target[1,0]>target[0,0]
    assert dashboard_outcomes(e)["missed_target_depth"] is None
    s.need[0,0] = 0.1
    s.need[2] = .25*target[2]
    cards = dashboard_outcomes(e)
    assert cards["outcome_cycle"]==7 and cards["retained_sub_lots"]
    assert cards["missed_target_depth"]==pytest.approx(.25)
    assert cards["missed_target_share"]==1/64 and cards["missed_basic_share"]==2/64
    report = compute_inequality_snapshot(state=s,backend=e.backend,config=e.config)
    panel = observed(e.config,s,s.market.previous_elastic_need)
    assert report.living_standard_mean==pytest.approx(panel["mean"].mean())
    assert report.fixed_basket_living_standard_mean==pytest.approx(panel["fixed"].mean())
    save_checkpoint(e,tmp_path)
    controller = ArtifactDashboardController(tmp_path)
    try:
        serving = controller.get_inequality_payload()
        assert {k:serving[k] for k in cards}==cards
    finally:
        controller.close()
    e = SimulationEngine.create(small("control"))
    e.cycle = 8
    assert not dashboard_outcomes(e)


def test_household_windows_count_a_reversal_without_double_charging_the_rise():
    from scripts.price_household_motion import window
    # Person 0 rises by 50% then drops by 30%, ending 5% above the original level.
    t = np.array([[10,10],[10,10],[15,5],[10.5,5],[10.5,5]],float)
    data = dict(target=t,mean=t.copy(),shortfall=t*0,fixed=1+t)
    v = window(data,1,5,2)
    assert v["event_periods"]==2
    assert v["events"]["large_up"]["n"]==1
    assert v["events"]["large_up"]["next_cut"]==1.
    assert v["events"]["large_up"]["next_below_before"]==0.
    assert v["events"]["large_up"]["under_twenty"]==0.
    assert v["events"]["small_up"]["missed"] is None
    assert v["sustained_20"]==.5
    with pytest.raises(ValueError):
        window(data,1,5,3)


def test_more_material_can_raise_the_old_cost_only_on_the_discrete_price_switch():
    from scripts.price_material_audit import cost_changes
    c = small("ready")
    ones = np.ones((1,2),dtype=np.float32)
    previous = (ones.astype(float)*2.,ones[:,0],ones*0,ones*4.,ones*.5,ones*4.)
    # 1.5 * 4 - 2 = 4, valued at 1/4; half a unit extra switches the full gap to 1/2.
    r = cost_changes(c,previous,ones*4,ones[0])
    assert (r["deficit_switched"],r["deficit_people"],r["deficit_increasing"]) == (2,1,2)
    assert r["max_deficit_penalty"]==pytest.approx(.75)
    # If the reserve is unfilled, a free half-lot does not shrink the gap.
    w = small("working")
    prior = (ones.astype(float)*2.,ones[:,0],ones*4./(1.-w.activity_discount),
             ones*6.,ones*.5,ones*4.)
    r = cost_changes(w,prior,ones*4,ones[0])
    assert (r["deficit_switched"],r["deficit_increasing"]) == (0,0)


@pytest.mark.parametrize("arm",["cover","buffer","pause","staged","stocked"])
def test_raise_must_cover_the_actual_increment_not_just_any_surplus(arm):
    c = small(arm)
    s = SimulationEngine.create(c).state
    s.needs_level.fill(2.)
    s.period_failure[3] = True
    s.period_time_debt[4] = -2*c.cycle_time_budget
    s.period_time_debt[5] = -.75*c.cycle_time_budget
    # Uniformly cheap replacement, but no credit in the current basket.
    s.efficiency.fill(1.)
    s.purchase_price.fill(.1)
    s.sales_price.fill(1.)
    s.recent_purchases.fill(1.e7)
    s.base_need[:] = c.base_need_vector()
    weights = s.base_need[0].copy()
    s.stock[:] = s.base_need*3.
    s.stock[0] = s.base_need[0]*1.02
    s.stock[1] = s.base_need[1]*1.3
    target,_ = prepare(c,opening(s),s.base_need,weights,np.zeros(0,dtype=TRADE))
    assert target[0]==pytest.approx(2 if arm in ("pause","staged","stocked") else 1.4)
    assert target[1]==pytest.approx(2.1)
    assert target[2]==pytest.approx(3 if arm=="staged" else 2.1)
    assert target[3]==pytest.approx(1.4)
    assert target[4]==pytest.approx(1)
    assert target[5]==pytest.approx(2.1)
