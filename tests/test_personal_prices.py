from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields, native_events
from emergent_money import legacy_search_backend
from emergent_money.analytics import _planner_capacity_bounds
from emergent_money.analytics import compute_good_snapshots, compute_monetary_aggregates
from emergent_money.cli import main
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module, _run_native_cycle
from emergent_money.long_run import save_checkpoint, load_checkpoint
from scripts.run_inventory_pairs import research_config
from scripts.replay_personal_prices import next_three, pricing, flows
from scripts.mature_capture import as_trades
from scripts.analyze_price_trials import load_series
from scripts.run_price_trials import diagnostics, check_record, journal_rows, ARMS
from scripts import run_price_trials
from scripts.price_followthrough import relayed, split_events, EVENT
from scripts.price_flow_basis import ledger, gates
from scripts.audit_price_search import assert_decisions, FIELDS, compare
from scripts.measure_price_cycles import scaled_config, summary, verify_checkpoint
from scripts import measure_price_cycles
from scripts.profile_price_search import parse_profile
from scripts.benchmark_price_search import check_live
from scripts.compare_price_decisions import changes, HASHES
from scripts.price_shelf_audit import classify
from scripts.price_welfare_audit import prepare as prepare_shadow, opening, achieved
from scripts.price_liquidity_basis import targets
from scripts.price_observation_audit import credits, periods, verify_step, payment_interval
from scripts.trace_inventory_circulation import TRADE


def config(**kwargs):
    small = replace(research_config(2039), population=48, goods=10, acquaintances=18,
                    active_acquaintances=18, demand_candidates=10, supply_candidates=10,
                    experimental_personal_prices=True)
    return replace(small, **kwargs)


@pytest.fixture
def native():
    if not getattr(_load_native_search_module(), 'PERSONAL_PRICES_ABI', 0):
        pytest.skip("Needs the isolated personal prices build")


def test_config_and_resume_guards(tmp_path):
    with pytest.raises(ValueError,match="Complete price"):
        config(experimental_personal_prices=False, experimental_complete_price_observations=True)
    with pytest.raises(RuntimeError,match="Complete price"):
        _run_native_cycle(SimpleNamespace(), merchant(experimental_complete_price_observations=True))
    with pytest.raises(SystemExit):
        main(["--resume-from","old","--experimental-complete-price-observations"])
    with pytest.raises(ValueError,match="Single inflow"):
        config(experimental_liquidity_single_inflow=True, experimental_exchange_media_reserve_bias=.1)
    with pytest.raises(RuntimeError,match="Single inflow"):
        _run_native_cycle(SimpleNamespace(), merchant(experimental_liquidity_single_inflow=True))
    with pytest.raises(SystemExit):
        main(["--resume-from","old","--experimental-liquidity-single-inflow"])
    with pytest.raises(ValueError,match="inventory bid"):
        config(experimental_inventory_bid_limit=False)
    with pytest.raises(ValueError):
        config(experimental_retail_price_window=0)
    with pytest.raises(ValueError):
        config(experimental_personal_prices=False, experimental_retail_price_window=4)
    with pytest.raises(ValueError):
        config(experimental_personal_prices=False, experimental_retail_replacement_floor=True)
    with pytest.raises(ValueError,match="Scarcity"):
        config(experimental_retail_floor_in_scarcity=True)
    with pytest.raises(SystemExit):
        main(["--experimental-retail-floor-in-scarcity"])
    with pytest.raises(RuntimeError,match="floor in scarcity"):
        _run_native_cycle(SimpleNamespace(), merchant(experimental_retail_replacement_floor=True,
                                                       experimental_retail_floor_in_scarcity=True))
    with pytest.raises(ValueError,match="single personal"):
        config(experimental_personal_prices=False, experimental_retail_step=True)
    with pytest.raises(ValueError,match="gross outflow"):
        config(experimental_personal_prices=False, experimental_price_gross_outflow=True)
    with pytest.raises(ValueError,match="Producer delivery"):
        config(experimental_producer_deliveries=True)
    with pytest.raises(RuntimeError,match="Producer delivery"):
        _run_native_cycle(SimpleNamespace(), merchant(experimental_price_gross_outflow=True,
                                                       experimental_producer_deliveries=True))
    with pytest.raises(ValueError,match="single personal"):
        config(experimental_retail_price_window=4, experimental_retail_step=True)
    with pytest.raises(SystemExit):
        main(["--experimental-retail-step"])
    with pytest.raises(RuntimeError,match="Retail step"):
        _run_native_cycle(SimpleNamespace(), SimulationEngine.create(config(experimental_retail_step=True)))
    with pytest.raises(RuntimeError,match="Gross price outflow"):
        _run_native_cycle(SimpleNamespace(), SimulationEngine.create(config(experimental_price_gross_outflow=True)))
    with pytest.raises(SystemExit):
        main(["--resume-from","old","--experimental-personal-prices"])
    e = SimulationEngine.create(config())
    with pytest.raises(RuntimeError,match="Personal prices"):
        _run_native_cycle(SimpleNamespace(),e)
    save_checkpoint(e,tmp_path)
    np.savez(tmp_path/"checkpoint_latest.npz",state__price_observations=np.empty(0))
    with pytest.raises(ValueError,match="personal price observations"):
        load_checkpoint(tmp_path)


def test_late_sales_count_once_and_do_not_change_calendar_totals(native):
    e = SimulationEngine.create(config())
    s = e.state
    assert not np.any(s.sum_period_sales_value)
    e._inventory_choice_stride = 9999
    observed = 0
    for _ in range(24):
        e.step()
        rows = e._inventory_trades.reshape(-1,9)
        book = np.zeros_like(s.price_observations)
        sold = np.zeros_like(s.sold_this_period)
        bought = np.zeros_like(s.purchased_this_period)
        for a,b,_,x,y,x_net,y_net,x_gross,_ in rows:
            a,b,x,y = map(int,(a,b,x,y))
            sold[a,y] += np.float32(y_net)
            sold[b,x] += np.float32(x_gross)
            bought[a,x] += np.float32(x_net)
            bought[b,y] += np.float32(y_net)
            if b < a:
                observed += 1
                book[b,x,0] += x_gross
                book[b,y,1] += y_net
        np.testing.assert_array_equal(s.price_observations,book)
        np.testing.assert_array_equal(s.sold_this_period,sold)
        np.testing.assert_array_equal(s.purchased_this_period,bought)
        LegacyCycleRunner(e)._reset_cycle_state()
        np.testing.assert_array_equal(s.price_observations,book)
    assert observed > 0


def merchant(use_value_price_floor_fraction=0., **kwargs):
    e = SimulationEngine.create(config(use_value_price_floor_fraction=use_value_price_floor_fraction, **kwargs))
    s = e.state
    s.time_remaining.fill(0.)
    s.stock.fill(0.)
    s.recent_production.fill(0.)
    s.recent_purchases.fill(10.)
    s.recent_sales.fill(10.)
    s.sales_price.fill(1.)
    s.purchase_price.fill(.7)
    s.sales_times.fill(2)
    s.sum_period_sales_value.fill(3.)
    return e


def rounded_floor():
    # 2063, cycle 479, agent 1146, g25: the f64 floor is only slightly higher
    # than the proposed bid. Both quotes are published as the same f32.
    floor = .8573749819032244
    assert floor/.95 > float(np.float32(.9025))
    assert np.float32(floor/.95) == np.float32(.9025)
    return floor


def test_price_floor_uses_published_precision_in_python():
    e = merchant(legacy_price_floor=rounded_floor())
    s = e.state
    s.purchase_price[0,0] = s.sales_price[0,0] = .9025
    LegacyCycleRunner(e)._apply_price_lower_bounds(0,0,production_cost=1.,role=11)
    assert s.purchase_price[0,0] == np.float32(rounded_floor())
    assert s.sales_price[0,0] == np.float32(.9025)


def test_price_floor_uses_published_precision_in_rust(native):
    e = merchant(legacy_price_floor=rounded_floor())
    s = e.state
    s.purchase_price[0,0] = .9025
    s.sales_price[0,0] = .95
    s.sales_times.fill(0)
    s.sum_period_sales_value.fill(0)
    s.stock[0,0] = 1000000.
    native_events(e,[(0,4)])
    assert s.role[0,0] == 11
    assert s.purchase_price[0,0] == np.float32(rounded_floor())
    assert s.sales_price[0,0] == np.float32(.9025)


def test_bid_hold_only_on_a_continuing_overstocked_intermediary(native):
    if not getattr(_load_native_search_module(),"HOLD_BID_ABI",0):
        pytest.skip("Needs isolated bid hold build")
    pair = [merchant(1.,**ARMS[arm]) for arm in ("retail","hold")]
    for e in pair:
        s = e.state
        s.role[0,:] = 11
        s.role[0,1] = 10
        s.talent_mask[0,:] = 0
        s.stock[0,:] = s.base_need[0,:]+1
        s.stock[0,2] = s.base_need[0,2]
        s.purchase_price[0,:] = .7
        s.price_observations[0,:,:2] = [0.,3.]
        s.price_observations[0,3,:2] = [3.,3.]
        s.price_observations[0,4,:2] = [2.5,3.]
        native_events(e,[(0,4)])
        assert np.all(s.role[0,:]==11)
    ordinary,held = [e.state for e in pair]
    np.testing.assert_array_equal(ordinary.sales_price,held.sales_price)
    assert ordinary.purchase_price[0,0]==1.
    assert held.purchase_price[0,0]==np.float32(.7)
    np.testing.assert_array_equal(ordinary.purchase_price[0,1:5],held.purchase_price[0,1:5])
    assert np.all(held.purchase_price[0]<held.sales_price[0])
    with pytest.raises(ValueError,match="Bid hold"):
        config(experimental_retail_hold_bid=True)
    with pytest.raises(RuntimeError,match="Bid hold"):
        _run_native_cycle(SimpleNamespace(), merchant(1.,**ARMS["hold"]))


def test_sell_through_gates_use_own_interval_only(native):
    e = merchant()
    s = e.state
    s.sold_this_period.fill(5.)
    s.price_observations[0,:2] = [[2.,4.],[4.,2.]]
    s.price_observations[1,0] = [1.,7.]
    native_events(e,[(0,4)])
    assert s.role[0,0] == 11
    np.testing.assert_allclose(s.sales_price[0,:2],[1.,1.3])
    np.testing.assert_allclose(s.purchase_price[0,:2],[.7*.95,.7*1.05])
    assert not s.price_observations[0].any()
    assert s.sold_this_period[0,0] == 5.
    np.testing.assert_array_equal(s.price_observations[1,0],[1.,7.])


@pytest.mark.parametrize("replacement", [False, True])
def test_price_memory_is_private_with_fixed_cultural_basket(native,replacement):
    pair = [merchant(1., experimental_retail_price_window=4,experimental_price_gross_outflow=True,
                     experimental_producer_deliveries=True,experimental_liquidity_single_inflow=True,
                     experimental_retail_replacement_floor=replacement,
                     experimental_retail_floor_in_scarcity=replacement) for _ in range(2)]
    for engine in pair:
        s = engine.state
        s.price_observations[0,:,0:2] = [8.,4.]
        s.price_observations[0,:,2:8] = [2.4,2.,5.,4.,8.,5.]
        s.price_observations[0,:,8] = 7.
        if replacement:
            s.price_observations[0,:,-2:] = [2.,10.]
        s.recent_production[0,1] = 11.
        s.recent_sales[0,1] = 12.
    # No new encounters. Neither private remote data nor aggregate evidence
    # should enter the price decision (the cultural basket itself is fixed).
    s = pair[1].state
    s.market.average_price[:] = 700.
    s.market.periodic_tce_cost[:] = 1.e5
    for key in ("sales_price","purchase_price","stock","recent_sales","recent_purchases",
                "friend_sold","price_observations","sum_period_sales_value"):
        getattr(s,key)[1:] = 400.
    for engine in pair:
        native_events(engine,[(0,4)])
    left,right = [e.state for e in pair]
    assert left.role[0,:2].tolist()==[11,12]
    for key in ("purchase_price","sales_price","price_observations","role","stock_limit"):
        np.testing.assert_array_equal(getattr(left,key)[0],getattr(right,key)[0])


def test_one_step_is_a_cap_not_a_compulsory_price_increase(native):
    e = merchant(experimental_retail_step=True)
    s = e.state
    s.price_observations[0,:4] = [[4.,2.],[4.,2.],[1.,5.],[4.,2.]]
    s.sum_period_sales_value[0,:4] = [3.,2.06,3.,1.94]
    native_events(e,[(0,4)])
    np.testing.assert_allclose(s.sales_price[0,:4], [1.05,1.02,1.,.98],rtol=1e-6)
    assert not s.price_observations[0].any()


def test_sell_through_depends_on_actual_debit_or_receipt():
    t = np.zeros(2,dtype=TRADE)
    t["actor"], t["peer"] = [0,2],[1,1]
    t["x"], t["y"] = [1,1],[0,0]
    t["x_gross"], t["x_net"] = [8.,11.], [6.,7.]
    t["y_gross"], t["y_net"] = [6.,7.], [5.,4.]
    outgoing,early,late = ledger(t, (3,2))
    np.testing.assert_array_equal(outgoing, [[1.,0.],[0.,0.],[3.,0.]])
    assert early[1,1] == 2. and late[1,1] == 4.
    sold = np.array([4.,9.,0.])
    bought = np.array([6.,9.,0.])
    net, partial, gross = gates(np.array([3.,0.,0.]),sold,bought,np.array([0.,2.,0.]),.5)
    np.testing.assert_array_equal(net, [False,False,False])
    np.testing.assert_array_equal(partial, [False,True,False])
    np.testing.assert_array_equal(gross, [True,True,False])


def test_distinct_relay_respects_personal_order_and_consumption():
    t = np.zeros(2,dtype=TRADE)
    t["actor"], t["peer"] = [0,2],[1,1]
    t["x"], t["y"] = [1,1],[0,0]
    early, late = split_events(t, 2)
    # No receipt booked for direct consumption by either initiator.
    assert early.tolist() == [(2,0,True),(0,1,False),(3,0,False),(4,1,False)]
    assert late.tolist() == [(2,2,True),(3,2,False)]
    v = np.array([(0,2,False),(0,1,True),(1,3,True),(1,3,False),
                  (2,1,True),(2,2,True),(2,1,False),(3,2,True),(3,1,False)],dtype=EVENT)
    any_transfer, distinct = relayed(v,(2,2))
    np.testing.assert_array_equal(any_transfer, [[False,True],[True,True]])
    np.testing.assert_array_equal(distinct, [[False,False],[True,True]])
    for arr in relayed(v[:0],(3,2)):
        assert not arr.any()


def test_window_counts_own_periods_not_trade_count(native):
    e = merchant(experimental_retail_price_window=4)
    s = e.state
    for i, expected in enumerate([1.075, 1.15, 1.225, 1.3, 1.3]):
        s.price_observations[0, 0, :2] = [4., 2.]
        s.sales_price[0, 0] = 1.
        s.purchase_price[0, 0] = .7
        s.sales_times[0, 0] = 2 if i else 20
        s.sum_period_sales_value[0, 0] = s.sales_times[0, 0] * 1.5
        native_events(e, [(0, 4)])
        assert s.sales_price[0, 0] == pytest.approx(expected)
        assert not s.price_observations[1].any()
    # Quiet periods must age out even the best observations.
    for _ in range(3):
        s.sales_times[0, 0] = 0
        s.sum_period_sales_value[0, 0] = 0.
        s.sales_price[0, 0] = 1.
        s.stock[0, 0] = 2 * e.config.min_trade_quantity
        native_events(e, [(0, 4)])
        assert s.sales_price[0, 0] == pytest.approx(.95)
    assert not s.price_observations[0, 0].any()


@pytest.mark.parametrize("continuous", [False, True])
def test_floor_scales_only_replenishable_retail_surplus(native, continuous):
    e = merchant(1., experimental_retail_replacement_floor=True, experimental_retail_floor_in_scarcity=continuous)
    s = e.state
    s.talent_mask.fill(0.)
    s.stock[0] = 1.5 * s.base_need[0]
    s.stock[0, 3] = 0.
    s.sales_price.fill(.1)
    s.purchase_price.fill(.08)
    s.sales_times.fill(0)
    s.sum_period_sales_value.fill(0.)
    s.recent_production[0, 4] = 12.
    s.recent_sales[0, 4] = 15.
    for g, coverage in enumerate([1., .5, 0., 1., 1., 1.]):
        amount = max(s.base_need[0,g], s.recent_sales[0,g]) * coverage
        s.price_observations[0,g,-2:] = [amount * (.4 if g != 5 else 1.3), amount]
    native_events(e, [(0, 4)])
    assert s.role[0, 4] != 11
    expected = np.array([.4, .7, 1., .4 if continuous else 1., 1., 1.])
    np.testing.assert_allclose(s.purchase_price[0,:6], expected, rtol=2e-6)
    np.testing.assert_allclose(s.sales_price[0,:4], expected[:4]/.95, rtol=2e-6)


def test_replacement_uses_own_gross_payment_per_net_receipt(native):
    e = SimulationEngine.create(config(experimental_retail_replacement_floor=True))
    e._inventory_choice_stride = 9999
    s = e.state
    ledger = np.zeros_like(s.price_observations[..., -2:])
    seen = set()
    for _ in range(24):
        old = s.sales_price.copy()
        e.step()
        events = e._inventory_trades.reshape(-1,9)
        i = 0
        for a in range(e.config.population):
            while i < len(events) and events[i, 0] == a:
                _,b,inv,x,y,x_net,y_net,x_gross,y_gross = events[i]
                b,x,y = map(int,(b,x,y))
                seen.add((bool(inv), b < a))
                if inv:
                    ledger[a,x] += (y_gross * old[a,y], x_net)
                ask = s.sales_price[b,x] if b < a else old[b,x]
                ledger[b,y] += (x_gross * ask, y_net)
                i += 1
            ledger[a] *= e.config.activity_discount
        assert i == len(events)
        np.testing.assert_allclose(s.price_observations[..., -2:], ledger, rtol=1e-12)
    assert len(seen) == 4


def test_own_gross_debit_does_not_change_reporting(native):
    seen = 0
    for gross in (False, True):
        e = SimulationEngine.create(config(experimental_price_gross_outflow=gross))
        s = e.state
        e._inventory_choice_stride = 9999
        for n in range(10):
            e.step()
            t = as_trades(e)
            a,b,x,y = (t[k] for k in ("actor","peer","x","y"))
            total = np.zeros_like(s.sold_this_period)
            np.add.at(total,(a,y),t["y_net"].astype(np.float32))
            np.add.at(total,(b,x),t["x_gross"].astype(np.float32))
            np.testing.assert_allclose(s.sold_this_period,total,rtol=1.e-6)
            seen += int((t["y_net"]!=t["y_gross"]).sum())
    assert seen>0


@pytest.mark.parametrize(("window","step","gross","delivery"), [(1,False,False,False), (4,False,False,False),
                                (1,True,False,False), (4,False,True,False), (4,False,True,True)])
@pytest.mark.parametrize("replacement", [False, True])
def test_native_replay_including_memory(native,tmp_path,monkeypatch,window,step,gross,delivery,replacement):
    cfg = config(experimental_retail_price_window=window, experimental_retail_step=step,
                 experimental_price_gross_outflow=gross,
                 experimental_producer_deliveries=delivery,
                 experimental_retail_replacement_floor=replacement)
    a,b = SimulationEngine.create(cfg),SimulationEngine.create(cfg)
    for n in range(20):
        monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","reference")
        metric = a.step()
        monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","optimized")
        assert b.step() == metric
        if n == 11:
            assert b.state.price_observations.any()
            save_checkpoint(b,tmp_path)
            b = load_checkpoint(tmp_path)
        arrays = dict(array_fields(b.state))
        for key,arr in array_fields(a.state):
            np.testing.assert_array_equal(arr,arrays[key],err_msg=key)


def test_price_decisions_detect_a_single_early_difference_even_when_totals_agree():
    metrics = dict(cycle=np.arange(1,5), count=np.ones(4))
    a = {f"{key}_{n}": np.zeros(4) for key in HASHES for n in range(4)}
    a["p99"] = np.full(4,np.nan)
    b = {k:v.copy() for k,v in a.items()}
    b["attempts_3"][1] = 2**32-1
    result = changes(metrics,metrics,a,b)
    assert result["attempts"] == dict(first=2,count=1)
    assert not result["other_diagnostics"] and not result["changed_metrics"]
    assert result["settlements"]["count"] == result["published"]["count"] == 0
    b["published_2"][3] = 2**32
    with pytest.raises(ValueError,match="Invalid digest"):
        changes(metrics,metrics,a,b)


def test_shelf_audit_separates_mandatory_raises_and_shelf_debits():
    v = np.ones((1,5))
    k = classify(stock=v, need=v, before_bid=v, before_ask=2*v, bid=1.1*v, ask=2.2*v,
                 floor=np.array([[1.1,1.,1.,1.,1.]]), merchant=v>0, previous=v>0,
                 bought=3*v, sold=np.array([[0,1,2.5,3,4]]),
                 deliveries=np.array([[0,1,2,2.5,3]]), tolerance=.5, discount=.95)
    assert k["raise_bid_while_stocking"] == 2
    assert k["floor_bid_stocking_retained_no_sales"] == 1
    assert k["floor_bid_stocking_retained_five_pct"] == 1
    assert k["floor_ask_stocking_retained_no_sales"] == 0
    assert k["raise_bid_while_stocking_above_floor"] == 1
    assert k["raise_bid_without_sale_above_floor"] == 0
    assert k["raise_ask_while_stocking_above_floor"] == 2
    assert k["raise_ask_only_gross_turnover"] == 1
    assert k["scarce_through"] == k["scarce_through_raised_bid"] == 3


def test_unsaleable_physical_surplus_is_not_debt_in_shadow():
    c = config(**ARMS["retail"])
    m = SimulationEngine.create(c)
    s = m.state
    fields = opening(s)
    fields["needs_level"][:] = 2.
    fields["stock"][:] = 3.*s.base_need.astype(float)
    fields["stock"][0,0] += 1.
    fields["recent_sales"][0,0] = 100
    fields["sold_last_period"][0,0] = 10*c.cycle_time_budget
    fields["sold_this_period"][:] = fields["sold_last_period"]
    fresh, audit = prepare_shadow(c,fields,s.base_need,s.base_need[0],np.empty(0,dtype=TRADE))
    assert audit["negative_persons"] == audit["negative_cells"] == 1
    assert audit["positive_excess_negative_value"] == audit["avoid_hard_cut"] == 1
    assert audit["changing_target"] == 1 and fresh[0]<fresh[1]


@pytest.mark.parametrize("arm",["retail","clamp","passive","bounded","uses"])
def test_welfare_shadow_reconstructs_personal_decisions_including_passive_trades(native,arm,tmp_path):
    if arm!="retail" and not getattr(_load_native_search_module(),"SURPLUS_RULE_ABI",0):
        pytest.skip("Needs isolated valuation build")
    c = config(**ARMS[arm])
    m = SimulationEngine.create(c)
    m._inventory_choice_stride = 1_000_000
    intervals = 0
    for i in range(22):
        if i==12:
            save_checkpoint(m,tmp_path)
            resumed = load_checkpoint(tmp_path)
            np.testing.assert_array_equal(m.state.price_observations,resumed.state.price_observations)
            assert resumed.config==c
            m = resumed
            m._inventory_choice_stride = 1_000_000
        state = m.state
        fields = opening(state)
        elastic = state.market.elastic_need.copy()
        metrics = measure_price_cycles._metrics_payload(m.step(),m)
        actual, shadow = prepare_shadow(c,fields,state.base_need,elastic,as_trades(m))
        np.testing.assert_array_equal(actual,state.needs_level)
        assert shadow["negative_persons"] >= shadow["changing_target"]
        report = achieved(c,state,elastic,metrics)
        assert report["mean"] >= 0
        if arm in ("passive","bounded"):
            np.testing.assert_array_equal(fields["observed_between"],state.price_observations[...,-1])
            intervals += np.count_nonzero(fields["observed_between"])
    if arm in ("passive","bounded"):
        assert intervals > 0


def test_private_valuation_flags_and_legacy_resume_guards():
    with pytest.raises(ValueError,match="Invalid experimental"):
        config(experimental_surplus_rule="market")
    with pytest.raises(ValueError,match="complete price"):
        config(experimental_surplus_rule="uses")
    with pytest.raises(ValueError,match="gross outflow"):
        config(experimental_surplus_rule="passive",experimental_complete_price_observations=True)
    with pytest.raises(ValueError,match="discount"):
        config(**ARMS["uses"],activity_discount=1.)
    with pytest.raises(SystemExit):
        main(["--resume-from","old","--experimental-surplus-rule","clamp"])
    with pytest.raises(RuntimeError,match="Surplus valuation"):
        _run_native_cycle(SimpleNamespace(),SimulationEngine.create(config(**ARMS["bounded"])))
    assert config(**ARMS["bounded"]).price_memory_width==10
    assert config(**ARMS["uses"]).price_memory_width==9


def test_live_auto_keeps_reference_and_opt_out(native,monkeypatch):
    if not getattr(_load_native_search_module(),"SURPLUS_RULE_ABI",0):
        pytest.skip("Needs isolated live selection metadata")
    monkeypatch.delenv("EM_PRICE_LIVE",raising=False)
    monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","auto")
    e = SimulationEngine.create(config(**ARMS["retail"]))
    e.step()
    assert e._price_live and e._native_basket_execution["live"]
    assert e._native_basket_execution["score_lookahead"] == 0
    legacy = SimulationEngine.create(config(experimental_personal_prices=False))
    legacy.step()
    assert not legacy._price_live
    monkeypatch.setenv("EM_PRICE_LIVE","0")
    e.step()
    assert not e._price_live and e._native_basket_execution["score_lookahead"]==1
    monkeypatch.setenv("EM_PRICE_LIVE","1")
    monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","reference")
    e.step()
    assert not e._price_live
    monkeypatch.setenv("EM_PRICE_LIVE","on")
    with pytest.raises(ValueError,match="EM_PRICE_LIVE"):
        e.step()


def test_parallel_capacity_matches_report_reference_with_ties(monkeypatch):
    module = _load_native_search_module()
    if not hasattr(module, "planner_greedy_bound"):
        pytest.skip("Needs native report planner")
    rng = np.random.default_rng(42)
    n, g = 257, 19
    r = rng.integers(0,6,(n,g)).astype(float)
    r[1,:] = 100
    budget = rng.random(n)
    budget[::5] = 0
    demand = rng.random(g)*10
    demand[::4] = 0
    cases = [(r, budget, demand), (r, budget, np.ones(g)),
             (r[:,::-1], budget[::-1], demand[::-1]), (rng.random((n,g)),budget,demand),
             (r, budget*0, demand), (r*0, budget, demand), (r,budget,demand*0)]
    def run():
        return [_planner_capacity_bounds(efficiency=a,time_budget=b,demand_vector=c,iterations=i)
                for a,b,c in cases for i in (0,1,18)]
    observed = run()
    monkeypatch.setattr(legacy_search_backend,"_load_native_search_module",lambda:None)
    assert observed == run()
    assert observed[2][0] > observed[2][1] > 0
    indices = np.zeros((g,n),dtype=np.int64)
    order = np.arange(g,dtype=np.int64)[None,:]
    with pytest.raises(ValueError,match="planner"):
        module.planner_greedy_bound(r,budget,demand,indices,order+1,1.,2,1e-6)
    indices[2,0] = -1
    with pytest.raises(ValueError,match="planner"):
        module.planner_greedy_bound(r,budget,demand,indices,order,1.,2,1e-6)


def test_trial_turn_digests_and_prices_survive_restart(native,tmp_path,monkeypatch):
    if not getattr(_load_native_search_module(),"COMPLETE_PRICE_ABI",0):
        pytest.skip("Needs the complete-price build")
    cfg = config(**ARMS["retail"])
    monkeypatch.setattr(run_price_trials,"configuration",lambda *_: cfg)
    monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","optimized")
    monkeypatch.setenv("EM_PRICE_LIVE","1")
    direct, split = tmp_path/"direct", tmp_path/"split"
    for path, target in ((direct,20),(split,9),(split,20)):
        run_price_trials.run(path,"retail",2039,target,verify_turns=True,recover=True)
    a,b = [p/"2039_retail" for p in (direct,split)]
    assert (a/"metrics.jsonl").read_bytes() == (b/"metrics.jsonl").read_bytes()
    before,after = (journal_rows(p/"prices.jsonl",20) for p in (a,b))
    for row in after:
        assert check_record(before,row)
        assert "published_3" in row and "attempts_3" in row and "settlements_3" in row
    verify_checkpoint(load_checkpoint(a),b)
    after[-1]["attempts_3"] ^= 1
    with pytest.raises(ValueError,match="disagrees"):
        check_record(before,after[-1])
    with pytest.raises(ValueError,match="mix"):
        run_price_trials.run(split,"retail",2039,21,recover=True)


def test_next_periods_do_not_leak_current_sale():
    keys = "scarcity learned floor_only surplus shifted sold stocked markdown".split()
    points = [{k:np.zeros((1,10),bool) for k in keys} for _ in range(4)]
    points[0]["scarcity"][:] = True
    points[0]["sold"][:] = True
    points[1]["sold"][0,0] = True
    points[3]["stocked"][0,0] = True
    stats = next_three(points)
    assert stats["rare"]["scarcity_both"] == 1
    assert stats["rare"]["scarcity_idle"] == 7
    assert stats["other"]["scarcity_idle"] == 2
    assert stats["all"]["scarcity_sold"] == 1


def test_recover_tail_verifies_every_field_except_timing(tmp_path):
    p = tmp_path/"prices.jsonl"
    p.write_text('{"cycle":1,"seconds":0.1,"trades":234}\n')
    rows = journal_rows(p,2)
    assert check_record(rows,dict(cycle=1,seconds=.3,trades=234))
    assert not check_record(rows,dict(cycle=2,seconds=.3,trades=123))
    with pytest.raises(ValueError,match="disagrees"):
        check_record(rows,dict(cycle=1,seconds=.1,trades=235))
    p.write_text('{"cycle":2}\n')
    with pytest.raises(ValueError,match="sequence"):
        journal_rows(p,2)
    p.write_text('{"cycle":1')
    with pytest.raises(ValueError,match="Incomplete"):
        journal_rows(p,2)


def test_order_audit_identifies_first_bit_and_rejects_nonfinite():
    a = np.zeros((8200,len(FIELDS)),float)
    b = a.copy()
    assert_decisions(a,b)
    b[8195,9] = np.nextafter(0.,1.)
    with pytest.raises(AssertionError, match="8195, quantity"):
        assert_decisions(a,b)
    with pytest.raises(AssertionError, match="shapes"):
        assert_decisions(a,b[:-1])
    a[0,3] = b[0,3] = np.nan
    with pytest.raises(AssertionError, match="Nonfinite"):
        assert_decisions(a,b)


def test_search_checks_reject_mislabelled_benchmarks(monkeypatch):
    line = "EM_PROFILE_BASKET cycle=21 first_valid_ms=13.7"
    assert parse_profile("warning\n"+line) == {"cycle":21, "first_valid_ms":13.7}
    with pytest.raises(ValueError,match="one basket profile"):
        parse_profile(line+"\n"+line)
    monkeypatch.setenv("EM_PRICE_LIVE", "1")
    assert check_live(SimpleNamespace(_price_live=True))
    with pytest.raises(ValueError,match="live search"):
        check_live(SimpleNamespace())


def test_frozen_inventory_weight_is_not_an_unconditional_boost():
    e = SimulationEngine.create(config())
    s = e.state
    s.friend_id[0] = np.arange(1,19)
    s.friend_sold[0,:,:] = 1.
    s.recent_production[:] = 0.
    s.recent_sales[0,:3] = [100.,50.,50.]
    s.recent_purchases[0,:3] = [50.,50.,50.]
    s.recent_inventory_inflow[0,:3] = [50.,50.,0.]
    cases = targets(e)
    double = cases["weighted"][0]
    once = cases["once"][0]
    assert double[0,0]>once[0,0] and double[0,1]<once[0,1]
    assert double[0,2]==once[0,2]
    assert cases["stock_only"][0][0,0]==once[0,0]
    assert cases["stock_only"][0][0,2]<once[0,2]
    for i in range(3):
        assert double[0,i] == pytest.approx(LegacyCycleRunner(e)._surplus_target_stock_limit(0,i))
    e.config.experimental_liquidity_single_inflow = True
    for i in range(3):
        assert once[0,i] == pytest.approx(LegacyCycleRunner(e)._surplus_target_stock_limit(0,i))
    s.recent_inventory_inflow[0,0] = 51.
    with pytest.raises(ValueError,match="subset"):
        targets(e)


@pytest.mark.parametrize("single", [False, True])
def test_local_dashboard_does_not_use_the_reserve_threshold(single):
    e = SimulationEngine.create(config(experimental_liquidity_single_inflow=single,
                                       experimental_local_liquidity_stock_bias=0.6,
                                       experimental_local_liquidity_min_sales=3.0))
    s = e.state
    s.friend_id[0] = np.arange(1,19)
    s.friend_sold[:] = 0.
    s.friend_sold[0,0,:4] = [1.,3.,5.,12.]
    s.friend_sold[0,1,1] = 1e-8
    s.recent_production[:] = 0.
    s.recent_purchases[0] = s.recent_inventory_inflow[0] = 30.
    s.recent_sales[0] = 30.
    r = LegacyCycleRunner(e)
    expected = compute_monetary_aggregates(s,e.backend)
    def snapshots(cfg):
        return {v.good_id:v for v in compute_good_snapshots(
            state=s,backend=e.backend,config=cfg,limit=None)}
    original = snapshots(e.config)
    changed = snapshots(replace(e.config,experimental_exchange_media_reserve_min_acceptance=100.))
    alternative = snapshots(replace(e.config,experimental_liquidity_single_inflow=not single))
    assert original[0].local_liquidity_score == 0.
    assert original[1].local_liquidity_score > 0.
    for g,v in original.items():
        assert v.local_liquidity_score == pytest.approx(r._local_liquidity_score(0,g)/e.config.population)
        gap = r._surplus_target_stock_limit(0,g)-float(s.stock_limit[0,g])
        assert v.local_liquidity_target_increment == pytest.approx(gap)
        assert changed[g].local_liquidity_score == v.local_liquidity_score
        assert alternative[g].exchange_media_reserve_score == v.exchange_media_reserve_score
    assert compute_monetary_aggregates(s,e.backend) == expected


def test_full_size_options_and_cycle_statistics(tmp_path):
    cfg = scaled_config(2039,"ledger",10000,100,100)
    assert cfg.acquaintances == cfg.active_acquaintances == 100
    assert cfg.goods == cfg.demand_candidates == cfg.supply_candidates == 100
    with pytest.raises(ValueError,match="distinct"):
        scaled_config(2039,"ledger",100,100,100)
    r = summary([dict(step=i,report=1.,write=2.,total=i+3,trades=0,proposed=0,known=100.)
                 for i in range(1,21)])
    assert r["16-20"]["total"]["mean"] == 21.
    e = SimulationEngine.create(config(experimental_retail_price_window=4))
    save_checkpoint(e,tmp_path)
    verify_checkpoint(e,tmp_path)
    e.state.price_observations[0,0,2] += 1
    with pytest.raises(ValueError,match="price_observations"):
        verify_checkpoint(e,tmp_path)


def test_price_cycle_measurement_keeps_verified_replay_and_refuses_modified_tail(native, tmp_path, monkeypatch):
    monkeypatch.setattr(measure_price_cycles,"priority",lambda:None)
    monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH","optimized")
    cfg = scaled_config(2039,"delivery",48,10,18)
    sample = SimulationEngine.create(cfg)
    sample.step()
    workers = sample._native_basket_execution["rayon_workers"]
    out,folder = tmp_path/"measurement.json",tmp_path/"case"
    def run(cycles, resume=True, keep=(2,)):
        measure_price_cycles.run(folder,cfg,cycles,2,workers,out,resume,keep)
    with pytest.raises(ValueError, match="scheduled"):
        run(2,False,(1,))
    run(2,False)
    run(4)
    assert load_checkpoint(folder/"state_2").cycle == 2
    r = json.loads(out.read_bytes())
    assert r["periods"] == 4 and [d["saved"] for d in r["samples"]] == [False,True,False,True]
    with (folder/"timings.jsonl").open("a",encoding="utf-8") as file:
        file.write('{"cycle": 5}\n')
    with pytest.raises(ValueError,match="must agree"):
        run(6)


@pytest.mark.parametrize("goods,single", [(10,False),(10,True),(64,False),(64,True)])
def test_reference_and_optimized_attempts_are_identical(native, monkeypatch, goods, single):
    monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH", "optimized")
    cfg = config(goods=goods, demand_candidates=goods, supply_candidates=goods,
                 experimental_liquidity_single_inflow=single,
                 experimental_retail_price_window=4, experimental_price_gross_outflow=True)
    plain, a, b = [SimulationEngine.create(cfg) for _ in range(3)]
    accepted = 0
    for period in range(12):
        plain.step()
        assert not hasattr(plain, "_price_attempts")
        if period == 11:
            # The opening-density diagnostic deliberately needs all scores.
            monkeypatch.setenv("EM_PRICE_LIVE", "0")
        result = compare(a,b,plain._native_basket_execution["rayon_workers"],period==11)
        if period == 11:
            assert set(result["density"]) == {"inventory","consumption"}
        accepted += result["accepted"]
        expected = dict(array_fields(plain.state))
        for key, arr in array_fields(b.state):
            np.testing.assert_array_equal(expected[key], arr)
    assert accepted > 0


def test_uncredited_boundary_and_late_quote():
    t = np.zeros(2,dtype=TRADE)
    for k in ("x_net","x_gross","y_net","y_gross"):
        t[k] = 1.
    t["actor"], t["peer"] = [0,1], [1,0]
    t["y"] = 1
    before = np.ones((2,2),np.float32)
    bids = np.array([[4,1],[9,1]],np.float32)
    # First trade: peer is indifferent. Second: peer has finished its turn
    # and published a new bid for Y, now valuing this transfer.
    after = bids.copy()
    after[0,1] = 4
    va, vb, ok, pa, pb = credits(t,(bids,before),(after,before))
    np.testing.assert_array_equal(pa,[2,3])
    np.testing.assert_array_equal(pb,[1,2])
    np.testing.assert_array_equal(ok,[False,True])
    np.testing.assert_array_equal(va,[0,3])
    np.testing.assert_array_equal(vb,[0,2])
    empty = np.zeros_like(before), np.zeros_like(before,dtype=int)
    (value,n),(late,n_late) = periods(t,va,vb,empty)
    np.testing.assert_array_equal(n,[[0,1],[1,1]])
    np.testing.assert_array_equal(value,[[0,0],[0,3]])
    np.testing.assert_array_equal(n_late,[[1,0],[0,0]])
    np.testing.assert_array_equal(late,[[2,0],[0,0]])


@pytest.mark.parametrize("gross",[True,False])
def test_four_observations_reconstruct_from_trade_legs(native,gross):
    e = SimulationEngine.create(config(experimental_retail_price_window=4,
                                       experimental_price_gross_outflow=gross))
    e._inventory_choice_stride = 1_000_000
    last = None
    trades = 0
    for _ in range(28):
        _,c,last = verify_step(e,last)
        trades += c["trades"]
    assert trades > 0


def test_price_alternative_only_counts_actual_consumption_payments():
    t = np.zeros(3,dtype=TRADE)
    for k in ("x_net","x_gross","y_net","y_gross"):
        t[k] = 1.
    t["actor"], t["peer"] = [0,1,1], [1,0,0]
    t["inventory"][-1] = True
    t["y"] = 1
    ask = np.ones((2,2),np.float32)
    bid = np.array([[2,1],[2,1]],np.float32)
    after = bid.copy()
    after[0,1] = 3
    alt = np.array([[1,2],[1,3]],np.float32)
    counts = payment_interval(t,(bid,ask),(after,ask),alt)
    assert counts["rare_payments"] == counts["rare_higher"] == 2
    assert counts["rare_closed"] == counts["rare_closed_value"] == 1


def test_journal_rejects_gaps_and_nonfinite_results(tmp_path):
    p = tmp_path/"data.jsonl"
    p.write_text('{"cycle":2,"price":1}',encoding="utf-8")
    with pytest.raises(ValueError,match="sequence"):
        load_series(p,1)
    p.write_text('{"cycle":1,"price":null}',encoding="utf-8")
    with pytest.raises(ValueError,match="Nonfinite"):
        load_series(p,1)


@pytest.mark.parametrize("arm", ARMS)
def test_reconstruct_private_floor_and_timing(native,arm):
    from emergent_money.config import PROPOSAL_RULES, BUFFER_RULES
    if (ARMS[arm].get("experimental_surplus_rule") in BUFFER_RULES
            and not getattr(_load_native_search_module(),"BUFFER_ABI",0)):
        pytest.skip("Needs the buffer build")
    proposed = ARMS[arm].get("experimental_surplus_rule") in PROPOSAL_RULES
    if (proposed and not getattr(_load_native_search_module(),"PROPOSAL_ABI",0)
        or ARMS[arm].get("experimental_retail_hold_bid") and not getattr(_load_native_search_module(),"HOLD_BID_ABI",0)
        or ARMS[arm].get("experimental_consumption_rule") and not getattr(
            _load_native_search_module(),"CONSUMPTION_RULE_ABI",0)):
        pytest.skip("Needs the matching isolated price policy build")
    if arm in ("clamp","passive","bounded","uses") and not getattr(_load_native_search_module(),"SURPLUS_RULE_ABI",0):
        pytest.skip("Needs isolated valuation build")
    e = SimulationEngine.create(config(**{"experimental_personal_prices": False, **ARMS[arm]}))
    e._inventory_choice_stride = 9999
    s = e.state
    prev = None
    observed = 0
    # In this small network a bootstrap dip can delay the first merchant
    # until turn 61. Check every intervening decision, including quiet ones.
    for _ in range(90 if proposed else 35):
        bid,ask = s.purchase_price.copy(),s.sales_price.copy()
        elastic = s.market.elastic_need.copy()
        role = s.role.copy()
        e.step()
        t = as_trades(e)
        assert diagnostics((bid,ask),t,s)["loss"] == 0
        now,after,cost = flows(t,s,gross_outflow=e.config.experimental_price_gross_outflow)
        if prev is not None:
            p = pricing(e.config,s,ask,elastic,prev,now,after,cost,role)
            observed += p["retail"].sum()
            if arm!="control":
                assert not p["inconsistent"].any()
        prev = after
    assert observed > 0
