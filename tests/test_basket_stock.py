from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields
from emergent_money.basket_gpu_session import capture_session
from emergent_money.cli import main
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import NativeLegacyCycleBackend, _load_native_search_module, _run_native_cycle
from emergent_money.long_run import load_checkpoint, save_checkpoint
from scripts.audit_basket_stock import balance, ledger
from scripts.check_basket_stock_flows import collect


def config(**kwargs):
    return replace(SimulationConfig(
        population=4, goods=2, acquaintances=2, active_acquaintances=2,
        demand_candidates=2, supply_candidates=2, experimental_native_stage_math=True,
        experimental_agent_basket_planning=True, experimental_session_replan_after_trade=True,
        experimental_stock_f64=True, experimental_no_roundtrip=True,
    ), **kwargs)


@pytest.fixture
def native():
    module = _load_native_search_module()
    if getattr(module, 'BASKET_STOCK_ABI', 0) != 1:
        pytest.skip('Requires the isolated Rust stock build')
    return module


def market(second=False, **kwargs):
    engine = SimulationEngine.create(config(**kwargs))
    s = engine.state
    s.friend_id[0] = [1, 2 if second else -1]
    s.friend_id[1:, 0] = 0
    s.recent_production[:] = 0
    s.recent_sales[:] = 20
    s.stock[:] = 40
    s.stock_limit[:] = 50
    s.stock_limit[0] = 100
    s.role[:] = 11
    s.role[0] = 12
    # Deliberately create a profitable quote in both directions.
    s.purchase_price[:] = 2
    s.sales_price[:] = 1
    s.transparency[:] = .95
    return engine


def trade(native, engine, limit=10, stage=1):
    trace = []
    native.run_phenomenon_session_stage(
        LegacyCycleRunner(engine), stage, np.array([0], np.int32), limit, trace=trace)
    return trace


def test_price_memory_at_rounded_gain_is_not_a_free_purchase(native):
    if not getattr(native, "COMPLETE_PRICE_ABI", 0):
        pytest.skip("Needs the complete-price build")
    cases = []
    for complete in (False, True):
        e = market(experimental_no_roundtrip=False, experimental_inventory_bid_limit=True,
                   experimental_personal_prices=True, experimental_complete_price_observations=complete)
        s = e.state
        s.stock[0,0] = 0.
        s.transparency.fill(1.)
        s.sales_price.fill(1.)
        s.purchase_price.fill(1.)
        # A single f32 ULP of headroom. The second gain rounds to 1.
        s.purchase_price[1,1] = np.nextafter(np.float32(1.), np.float32(2.))
        row, = trade(native, e, limit=1)
        assert row[3] == 0 and s.stock[0,0] > 0.
        assert s.sales_times.sum() == s.purchase_times.sum() == 2
        cases.append((row, s))
    (before, left), (after, right) = cases
    assert before == after
    np.testing.assert_array_equal(left.stock, right.stock)
    assert left.sum_period_sales_value.sum() == left.sum_period_purchase_value.sum() == 0.
    for i, g in ((0,1), (1,0)):
        assert right.sum_period_sales_value[i,g] == pytest.approx(1.)
        assert right.sum_period_purchase_value[i,1-g] == pytest.approx(1.)


@pytest.mark.parametrize("single", [False, True])
def test_native_stock_target_counts_a_receipt_once_if_requested(native,single):
    if not getattr(native,"SINGLE_INFLOW_ABI",0):
        pytest.skip("Needs the single-inflow build")
    e = market(experimental_no_roundtrip=False, experimental_inventory_bid_limit=True,
               experimental_personal_prices=True, experimental_liquidity_single_inflow=single,
               experimental_local_liquidity_stock_bias=1.)
    s = e.state
    s.stock[0,0] = 0.
    s.stock[0,1] = 1000.
    s.friend_sold[0,0,0] = 10.
    s.recent_purchases[0,0] = s.recent_inventory_inflow[0,0] = 20.
    target = LegacyCycleRunner(e)._surplus_target_stock_limit(0,0)
    assert target == pytest.approx(100. + (19. if single else 9.5))
    row, = trade(native,e,limit=1)
    assert row[0] == 0 and row[3] == 0
    assert row[5] == pytest.approx(target)
    assert s.recent_inventory_inflow[0,0] == s.recent_purchases[0,0] > 20.


def test_experiments_off_by_default_and_fail_closed(monkeypatch):
    default = SimulationConfig()
    assert not default.experimental_stock_f64 and not default.experimental_no_roundtrip
    for key in ('experimental_stock_f64', 'experimental_no_roundtrip'):
        with pytest.raises(ValueError, match='single-pass'):
            replace(default, **{key: True})
    with pytest.raises(ValueError, match='single-pass'):
        config(experimental_session_disable_replan_cache=True)
    engine = market()
    with pytest.raises(RuntimeError, match='isolated'):
        _run_native_cycle(SimpleNamespace(), engine)
    monkeypatch.setattr('emergent_money.legacy_cycle_native._load_native_search_module', lambda: None)
    with pytest.raises(RuntimeError, match='no Python fallback'):
        engine.step()
    assert engine.cycle == 0


def test_resume_cannot_silently_discard_experiment_flags(capsys):
    with pytest.raises(SystemExit):
        main(['--resume-from', 'old', '--experimental-stock-f64'])
    assert 'Resume restores stock settings' in capsys.readouterr().err


@pytest.mark.parametrize('wide', [False, True])
def test_cuda_capture_does_not_silently_change_rules(wide):
    with pytest.raises(ValueError, match='not the CUDA'):
        capture_session(market(experimental_stock_f64=wide, experimental_no_roundtrip=not wide), 0, None)


def test_ledger_separates_roundoff_from_friction():
    before = np.array([[2**28, 2**28], [20, 20]], dtype=np.float64)
    # Each sender releases two units; one reaches each recipient.
    trace = [[0, 0, 1, 0, 1, 1, 1, 1, .5, .5]]
    after = before + [[1, -2], [-2, 1]]
    assert ledger(before, after, trace)['absolute_error_sum'] == 0
    narrow = ledger(before.astype(np.float32), after.astype(np.float32), trace)
    assert narrow['absolute_error_sum'] == 3 and narrow['actor_unchanged'] == 1


def test_balance_counts_consumption_spoilage_and_friction_once():
    engine = market()
    s = engine.state
    opening = s.stock.sum(0)
    s.need[:] = s.base_need
    s.produced_this_period[:] = 0
    s.produced_this_period[0, 0] = 8
    s.need[0, 0] = 0
    s.spoilage[0, 0] = 2
    s.market.periodic_tce_cost[0] = 3
    s.stock[0, 0] += 8 - 1 - 2 - 3
    assert balance(engine, opening)['residual'] == [0, 0]


@pytest.mark.parametrize('wide', [False, True])
def test_reverse_waits_for_a_new_opportunity(native, wide):
    control = market(experimental_stock_f64=wide, experimental_no_roundtrip=False)
    t = trade(native, control)
    assert len(t) == 10 and all(a[:3] == b[2::-1] for a, b in zip(t, t[1:]))
    engine = market(experimental_stock_f64=wide)
    assert trade(native, engine) == t[:1]
    assert engine.state.purchase_times[0].sum() == 1
    # A new session with the same peer may replenish the previous payment.
    assert trade(native, engine)[0][:3] == t[0][2::-1]


def test_same_pair_with_another_peer_does_not_unlock_the_reverse(native):
    engine = market(second=True)
    t = trade(native, engine)
    assert [event[:4] for event in t] == [[0, 0, 1, 0], [0, 1, 1, 0]]


def test_resale_to_another_peer_remains_possible(native):
    engine = market(second=True)
    engine.state.stock[2] = [0, 100]
    t = trade(native, engine)
    assert [event[:4] for event in t] == [[0, 0, 1, 0], [1, 1, 0, 0]]


def test_third_good_reopens_the_skipped_quote(native):
    engine = market(second=True, goods=3, demand_candidates=3, supply_candidates=3)
    s = engine.state
    s.base_need[:] = 1
    s.stock[1] = [40, 40, 0]
    s.stock_limit[1] = [70, 50, 0]
    s.stock[2] = [0, 0, 40]
    s.stock_limit[2] = [10, 0, 0]
    # First peer supplies g0 for g1. Second supplies g2 for some of that g0.
    # Returning to the first for g1 now requires rewinding the skipped row.
    t = trade(native, engine, limit=3)
    assert [event[:4] for event in t] == [[0, 0, 1, 0], [2, 1, 0, 0], [1, 0, 0, 0]]


def test_small_transfer_visible_even_above_float32_resolution(native):
    engine = market()
    s = engine.state
    s.stock[0] = 2**29
    s.stock_limit[0] = 2**30
    before = s.stock[:2].copy()
    t = trade(native, engine, limit=1)
    assert len(t) == 1 and t[0][3] == 0
    assert (s.stock[:2] != before).all()
    assert ledger(before, s.stock[:2], t)['max_error'] < 1e-7


@pytest.fixture
def memory_native(native):
    if getattr(native, 'BASKET_TRADE_MEMORY_ABI', 0) != 1:
        pytest.skip('Requires the isolated memory build')
    return native


def memory_market(**kwargs):
    return market(experimental_trade_memory=True, experimental_no_roundtrip=False, **kwargs)


def test_memory_requires_its_own_compatible_mode(capsys):
    with pytest.raises(ValueError, match='Trade memory'):
        config(experimental_trade_memory=True)
    with pytest.raises(ValueError, match='float64'):
        memory_market(experimental_stock_f64=False)
    with pytest.raises(RuntimeError, match='Trade memory'):
        _run_native_cycle(SimpleNamespace(BASKET_STOCK_ABI=1), memory_market())
    engine = memory_market()
    stage = NativeLegacyCycleBackend(SimpleNamespace(BASKET_STOCK_ABI=1), LegacyCycleRunner(engine),
                                     engine.config, engine.state, engine.state.market)
    with pytest.raises(RuntimeError, match='Trade memory'):
        stage.run_phenomenon_session_stage(deal_type=1, proposer_ids=(0,), max_attempts=1)
    with pytest.raises(SystemExit):
        main(['--resume-from', 'old', '--experimental-trade-memory'])
    assert 'Resume restores' in capsys.readouterr().err


@pytest.mark.parametrize('peer_bid,actor_bid,reason', [(2, 2, 7), (6, 1, 8)])
def test_memory_respects_both_local_vetoes(memory_native, peer_bid, actor_bid, reason):
    e = memory_market(tce_f64=True)
    e.state.purchase_price[0] = actor_bid
    e.state.purchase_price[1:] = peer_bid
    before = e.state.stock[:2].copy()
    trace = trade(memory_native, e)
    assert [t[3] for t in trace] == [0, reason]
    assert e.state.purchase_times.sum() == 2
    assert ledger(before, e.state.stock[:2], trace)['accepted'] == 1
    expected = np.zeros(2)
    collect(trace[:1], expected, 0, e.state.friend_id[0], None)
    np.testing.assert_array_equal(e.state.market.periodic_tce_cost, expected)
    assert trade(memory_native, e)[0][3] == 0


def test_memory_keeps_other_peer_available(memory_native):
    e = memory_market(second=True)
    e.state.stock[2] = [0, 100]
    trace = trade(memory_native, e)
    assert [t[:4] for t in trace] == [[0, 0, 1, 0], [1, 0, 0, 7], [1, 1, 0, 0]]


@pytest.mark.parametrize('paid_again', [False, True])
def test_memory_replaces_only_the_net_intervening_outflow(memory_native, paid_again):
    e = memory_market(second=True, goods=3, demand_candidates=3, supply_candidates=3)
    s = e.state
    s.base_need[:] = 1
    s.purchase_price[0] = 3
    s.purchase_price[1:] = 1
    s.stock[1] = [40, 40, 0]
    s.stock_limit[1] = [70, 50, 0]
    s.stock[2] = [0, 0, 40]
    s.stock_limit[2] = [0, 5, 0] if paid_again else [5, 0, 0]
    before = s.stock[:3].copy()
    trace = trade(memory_native, e, limit=30)
    executed = [t for t in trace if t[3] == 0]
    assert executed[0][:3] == [0, 0, 1]
    assert executed[1][:3] == [2, 1, int(paid_again)]
    if paid_again:
        assert len(executed) == 3 and executed[2][:3] == [1, 0, 0]
        assert executed[2][6] == pytest.approx(executed[1][6]*executed[1][7]/executed[1][9])
    else:
        assert len(executed) == 2
    assert s.stock[0, 1] == pytest.approx(before[0, 1]-executed[0][6]*executed[0][7]/executed[0][9])
    assert ledger(before, s.stock[:3], trace)['max_error'] < 1e-10


def test_memory_survives_checkpoint_without_leaking_receipts(memory_native, tmp_path):
    e = memory_market(tce_f64=True)
    e.step()
    save_checkpoint(e, tmp_path)
    other = load_checkpoint(tmp_path)
    assert other.config == e.config
    assert other.step() == e.step()
    np.testing.assert_array_equal(other.state.stock, e.state.stock)


def test_unbookable_leg_cannot_create_turnover_or_experience(native):
    engine = market(second=True)
    s = engine.state
    s.stock[1, 1] = 1e20
    s.stock_limit[1, 1] = 2e20
    s.stock_limit[0, 1] = 40
    before = {name: a.copy() for name, a in array_fields(s)}
    assert trade(native, engine, limit=1)[0][3] == 6
    for name, a in array_fields(s):
        np.testing.assert_array_equal(a, before[name], err_msg=name)
    # Same pair of goods, different peer. A failed transfer must not veto that peer.
    t = trade(native, engine, limit=2)
    assert [event[:4] for event in t] == [[0, 0, 1, 6], [0, 1, 1, 0]]


def test_no_roundtrip_guard_does_not_change_consumption(native):
    a = market(experimental_no_roundtrip=False)
    b = market()
    for engine in (a, b):
        engine.state.need[0, 0] = 8
        engine.state.stock[0, 0] = 0
    control = trade(native, a, stage=2)
    assert control and control == trade(native, b, stage=2)
    np.testing.assert_array_equal(a.state.stock, b.state.stock)


@pytest.fixture
def bid_native(native):
    if getattr(native, "BASKET_INVENTORY_BID_ABI", 0) != 1:
        pytest.skip("Requires the isolated inventory-bid build")
    return native


def test_inventory_bid_limit_isolated_and_fail_closed(capsys):
    assert not SimulationConfig().experimental_inventory_bid_limit
    for opts in (dict(experimental_no_roundtrip=True),
                 dict(experimental_no_roundtrip=False, experimental_trade_memory=True),
                 dict(experimental_no_roundtrip=False, experimental_stock_f64=False)):
        with pytest.raises(ValueError, match="Inventory bid limit"):
            config(experimental_inventory_bid_limit=True, **opts)
    e = market(experimental_no_roundtrip=False, experimental_inventory_bid_limit=True)
    with pytest.raises(RuntimeError, match="Inventory bid limit"):
        _run_native_cycle(SimpleNamespace(BASKET_STOCK_ABI=1), e)
    with pytest.raises(SystemExit):
        main(["--resume-from", "old", "--experimental-inventory-bid-limit"])
    assert "Resume restores" in capsys.readouterr().err


@pytest.mark.parametrize("role", [10, 11, 12])
@pytest.mark.parametrize("stage", [1, 2])
def test_inventory_bid_limit_only_applies_to_acting_inventory_buyer(bid_native, role, stage):
    actual = market(experimental_no_roundtrip=False, experimental_inventory_bid_limit=True)
    expected = market(experimental_no_roundtrip=False)
    for e in (actual, expected):
        e.state.role[0] = role
        e.state.stock[0, 0] = 0
        e.state.need[0, 0] = 8
        e.state.purchase_price[0, 1] = .7
    before = actual.state.purchase_price.copy()
    if stage == 1:
        expected.state.purchase_price[0, 0] = 1.
    # The partner still bids 2. Capping the partner too would remove this trade.
    result = trade(bid_native, actual, stage=stage)
    assert result and result[0][3] == 0
    assert result == trade(bid_native, expected, stage=stage)
    np.testing.assert_array_equal(actual.state.purchase_price, before)
    expected.state.purchase_price[:] = before
    other = dict(array_fields(expected.state))
    for name, arr in array_fields(actual.state):
        np.testing.assert_array_equal(arr, other[name], err_msg=name)


@pytest.mark.parametrize("gross", [False, True])
def test_private_sale_and_purchase_book_both_sides_before_close(bid_native, gross):
    if getattr(bid_native, "PRICE_OUTFLOW_ABI", 0) != 1:
        pytest.skip("Requires the isolated price-outflow build")
    e = market(experimental_no_roundtrip=False, experimental_inventory_bid_limit=True,
               experimental_personal_prices=True, experimental_price_gross_outflow=gross)
    s = e.state
    s.stock[0, 0] = 0
    s.purchase_price[0, 1] = .7
    opening = s.stock.copy()
    events = trade(bid_native, e, limit=1)
    assert len(events) == 1 and events[0][:4] == [0, 0, 1, 0]
    delta = s.stock - opening
    assert -delta[0, 1] > delta[1, 1] > 0
    assert -delta[1, 0] > delta[0, 0] > 0
    expected = np.zeros_like(s.price_observations)
    expected[0, 1, 0] = -delta[0, 1] if gross else delta[1, 1]
    expected[1, 0, 0] = -delta[1, 0]
    expected[0, 0, 1] = delta[0, 0]
    expected[1, 1, 1] = delta[1, 1]
    np.testing.assert_allclose(s.price_observations, expected, rtol=1e-12)
    assert s.sold_this_period[0, 1] == np.float32(delta[1, 1])


def test_inventory_bid_limit_removes_crossed_quotes_without_veto(bid_native):
    a = market(experimental_no_roundtrip=False, experimental_inventory_bid_limit=True)
    b = market(experimental_no_roundtrip=False)
    for e in (a, b):
        e.state.purchase_price[1:] = 1.
    assert trade(bid_native, b)[0][3] == 0
    assert not trade(bid_native, a)


def test_inventory_bid_limit_multiple_proposers_do_not_share_adjusted_prices(bid_native):
    results = []
    for batches in ([[0], [1]], [[0, 1]]):
        e = market(experimental_no_roundtrip=False, experimental_inventory_bid_limit=True)
        e.state.role[:] = 11
        e.state.friend_id[1] = [0, -1]
        runner = LegacyCycleRunner(e)
        trace = []
        for batch in batches:
            bid_native.run_phenomenon_session_stage(runner, 1, np.array(batch, np.int32), 1, trace=trace)
        results.append(trace)
    assert len(results[0]) == 2 and all(t[3] == 0 for t in results[0])
    assert results[0] == results[1]


def test_tce_f64_does_not_fall_back_to_float32():
    e = market(tce_f64=True, experimental_stock_f64=False, experimental_no_roundtrip=False)
    with pytest.raises(RuntimeError, match='TCE'):
        _run_native_cycle(SimpleNamespace(BASKET_STOCK_ABI=1), e)
    with pytest.raises(ValueError, match='not the CUDA'):
        capture_session(e, 0, None)
    e.state.market.periodic_tce_cost = e.state.market.periodic_tce_cost.astype(np.float32)
    with pytest.raises(ValueError, match='both TCE arrays'):
        _run_native_cycle(SimpleNamespace(BASKET_TCE_ABI=1), e)


@pytest.mark.parametrize('stage', [1, 2])
@pytest.mark.parametrize('wide', [False, True])
def test_tce_both_legs_survive_large_accumulated_losses(native, stage, wide):
    if not getattr(native, 'BASKET_TCE_ABI', 0):
        pytest.skip('Requires float64 TCE reporting')
    e = market(tce_f64=True, experimental_stock_f64=wide)
    s = e.state
    if stage == 2:
        s.need[0, 0] = 8
        s.stock[0, 0] = 0
    initial = float(2**32)
    expected = np.full(2, initial)
    s.market.periodic_tce_cost[:] = initial
    trace = trade(native, e, limit=1, stage=stage)
    assert collect(trace, expected, 0, s.friend_id[0], None) == 1
    assert (expected > initial).all()
    np.testing.assert_array_equal(s.market.periodic_tce_cost, expected)
    LegacyCycleRunner(e)._finalize_cycle_after_agent_loop()
    snapshot = e.snapshot_metrics()
    np.testing.assert_array_equal(s.market.cost_of_tce_in_time, expected * s.market.average_price)
    assert snapshot.periodic_tce_cost_total == expected.sum()
    assert snapshot.tce_cost_in_time_total == (expected * s.market.average_price).sum()
    assert snapshot.periodic_spoilage_total == 0
    LegacyCycleRunner(e)._reset_cycle_state()
    assert not s.market.periodic_tce_cost.any() and not s.market.cost_of_tce_in_time.any()


@pytest.mark.parametrize('wide,guard', [(False, False), (True, False), (True, True)])
def test_tce_reporting_never_changes_decisions(native, tmp_path, wide, guard):
    if not getattr(native, 'BASKET_TCE_ABI', 0):
        pytest.skip('Requires float64 TCE reporting')
    c = config(population=32, goods=12, acquaintances=10, active_acquaintances=10,
               demand_candidates=12, supply_candidates=12,
               experimental_stock_f64=wide, experimental_no_roundtrip=guard)
    old = SimulationEngine.create(c)
    new = SimulationEngine.create(replace(c, tce_f64=True))
    changed = False
    for i in range(24):
        a, b = old.step(), new.step()
        assert a.accepted_trade_count == b.accepted_trade_count
        changed |= a.periodic_tce_cost_total != b.periodic_tce_cost_total
        actual = dict(array_fields(new.state))
        for key, arr in array_fields(old.state):
            if key not in ('market.periodic_tce_cost', 'market.cost_of_tce_in_time'):
                np.testing.assert_array_equal(arr, actual[key], err_msg=key)
        if i == 11:
            save_checkpoint(new, tmp_path)
            new = load_checkpoint(tmp_path)
            assert new.config.tce_f64
            assert new.state.market.periodic_tce_cost.dtype == np.float64
            assert new.state.market.cost_of_tce_in_time.dtype == np.float64
            assert new.history[-1] == b
            for name in ('periodic_tce_cost', 'cost_of_tce_in_time'):
                np.testing.assert_array_equal(getattr(new.state.market, name), actual['market.' + name])
    assert changed


@pytest.mark.parametrize("wide,guard,bid_limit", [
    (False, False, False), (True, False, False), (False, True, False), (True, True, False),
    pytest.param(True, False, True, id="inventory_bid_limit"),
])
def test_checkpoint_continuation_and_search_parity(native, tmp_path, monkeypatch, wide, guard, bid_limit):
    if bid_limit and getattr(native, "BASKET_INVENTORY_BID_ABI", 0) != 1:
        pytest.skip("Requires the isolated inventory-bid build")
    c = config(population=32, goods=12, acquaintances=10, active_acquaintances=10,
               demand_candidates=12, supply_candidates=12,
               experimental_stock_f64=wide, experimental_no_roundtrip=guard,
               experimental_inventory_bid_limit=bid_limit)
    a = SimulationEngine.create(c)
    a.state.stock[0, 1] = 2**28 + .125
    save_checkpoint(a, tmp_path)
    b = load_checkpoint(tmp_path)
    assert b.config == a.config
    assert b.state.stock.dtype == (np.float64 if wide else np.float32)
    np.testing.assert_array_equal(a.state.stock, b.state.stock)
    for i in range(24):
        monkeypatch.setenv('EM_NATIVE_BASKET_SEARCH', 'reference')
        expected = a.step()
        monkeypatch.setenv('EM_NATIVE_BASKET_SEARCH', 'optimized')
        assert b.step() == expected
        other = dict(array_fields(b.state))
        for name, arr in array_fields(a.state):
            np.testing.assert_array_equal(arr, other[name], err_msg=name)
        if i == 11:
            save_checkpoint(b, tmp_path)
            b = load_checkpoint(tmp_path)
