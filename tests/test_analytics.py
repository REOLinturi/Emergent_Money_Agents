import numpy as np
import pytest

import emergent_money.analytics as analytics
from emergent_money.agent_wave_probe import array_fields
from emergent_money.analytics import compute_good_snapshots, compute_inequality_snapshot
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.state import ROLE_CONSUMER, ROLE_RETAILER


@pytest.mark.parametrize('population,goods,friends', [(9, 3, 2), (129, 100, 30)])
@pytest.mark.parametrize('mode', ['empty', 'random', 'threshold'])
def test_cycle_aggregates_match_full_tables_without_unused_local_work(
    monkeypatch, population, goods, friends, mode,
):
    config = SimulationConfig(population=population, goods=goods, acquaintances=friends,
        active_acquaintances=friends, demand_candidates=goods, supply_candidates=goods)
    engine = SimulationEngine.create(config)
    state, rng = engine.state, np.random.default_rng(41)
    state.friend_id[::3, ::2] = -1
    if mode != 'empty':
        state.role[:] = rng.integers(10, 13, state.role.shape)
        state.stock[:] = rng.uniform(0, 20, state.stock.shape)*state.base_need
        state.needs_level[:] = rng.uniform(1, 5, population)
        state.purchase_price[:] = rng.uniform(.01, 20, state.stock.shape)
        state.sales_price[:] = rng.uniform(.01, 20, state.stock.shape)
        for name in ('recent_purchases', 'recent_sales', 'recent_inventory_inflow',
                     'recent_purchase_value', 'recent_sales_value', 'recent_inventory_inflow_value'):
            getattr(state, name)[:] = rng.uniform(0, 20, state.stock.shape)
        state.market.periodic_tce_cost[:] = rng.uniform(0, 20, goods)
        for name in ('friend_sold', 'friend_purchased'):
            getattr(state, name)[:] = rng.uniform(0, 20, state.friend_sold.shape)
        if mode == 'threshold':
            threshold = np.float32(analytics._EPSILON)
            values = np.array([0, np.nextafter(threshold, np.float32(0)), threshold,
                np.nextafter(threshold, np.float32(np.inf)),
                np.nextafter(np.float32(0), np.float32(1))], np.float32)
            state.friend_sold[:] = np.resize(values, state.friend_sold.shape)
            state.friend_purchased[:] = np.resize(values[::-1], state.friend_purchased.shape)
            state.recent_purchase_value[:] = 0
    before = {name: value.copy() for name, value in array_fields(state)}
    full = analytics._good_metric_arrays(state, engine.backend)
    expected = tuple(value for name in ('monetary_score', 'value_weighted_monetary_score',
        'exchange_media_score') for value in analytics._score_concentration_and_rare_share(
            full[name], full['is_rare']))
    assert 'intermediation_purity_score' in full and 'local_liquidity_score' in full

    def unused(*args, **kwargs):
        raise AssertionError('Cycle aggregates must not compute unused local table diagnostics')
    monkeypatch.setattr(analytics, '_local_liquidity_diagnostic_arrays', unused)
    compact = analytics._good_metric_arrays(state, engine.backend, include_local_diagnostics=False)
    assert 'local_liquidity_score' not in compact and 'intermediation_purity_score' not in compact
    for name in compact:
        np.testing.assert_array_equal(compact[name], full[name], err_msg=name)
    assert analytics.compute_monetary_aggregates(state, engine.backend) == expected
    engine.snapshot_metrics()
    for name, value in array_fields(state):
        np.testing.assert_array_equal(value, before[name], err_msg=name)


@pytest.mark.parametrize('epsilon',[1e-6,1e-46,
    float(np.float32(1e-6)) + np.spacing(np.float64(np.float32(1e-6))),
    float(np.float32(1e-6)) - np.spacing(np.float64(np.float32(1e-6)))])
def test_native_circulation_predicate_preserves_float64_threshold(monkeypatch,epsilon):
    monkeypatch.setattr(analytics,'_EPSILON',epsilon)
    config=SimulationConfig(population=13,goods=9,acquaintances=4,
        active_acquaintances=4,demand_candidates=9,supply_candidates=9)
    engine=SimulationEngine.create(config)
    threshold=np.float32(epsilon)
    values=np.array([0,np.nextafter(threshold,np.float32(0)),threshold,
        np.nextafter(threshold,np.float32(np.inf)),np.nextafter(np.float32(0),np.float32(1))],np.float32)
    engine.state.friend_sold[:]=np.resize(values,engine.state.friend_sold.shape)
    engine.state.friend_purchased[:]=np.resize(values[::-1],engine.state.friend_purchased.shape)
    full=analytics._good_metric_arrays(engine.state,engine.backend)
    compact=analytics._good_metric_arrays(engine.state,engine.backend,include_local_diagnostics=False)
    for name in compact:
        np.testing.assert_array_equal(compact[name],full[name],err_msg=name)


def test_monetary_score_requires_retailer_intermediation_role() -> None:
    config = SimulationConfig(
        population=4,
        goods=2,
        acquaintances=1,
        active_acquaintances=1,
        demand_candidates=1,
        supply_candidates=1,
    )
    engine = SimulationEngine.create(config=config, backend_name="numpy")
    state = engine.state

    state.role[...] = ROLE_CONSUMER
    state.purchase_price[...] = 1.0
    state.sales_price[...] = 1.0
    state.recent_purchases[...] = 0.0
    state.recent_sales[...] = 0.0
    state.recent_inventory_inflow[...] = 0.0
    state.recent_purchase_value[...] = 0.0
    state.recent_sales_value[...] = 0.0
    state.recent_inventory_inflow_value[...] = 0.0

    # Large ordinary stock inflow is not money-like unless the agent is using
    # the good as an intermediary/retailer good.
    state.recent_purchases[:, 0] = np.array([100.0, 90.0, 80.0, 70.0], dtype=np.float32)
    state.recent_sales[:, 0] = np.array([90.0, 80.0, 70.0, 60.0], dtype=np.float32)
    state.recent_inventory_inflow[:, 0] = state.recent_purchases[:, 0]

    state.role[:2, 1] = ROLE_RETAILER
    state.recent_purchases[:2, 1] = np.array([10.0, 8.0], dtype=np.float32)
    state.recent_sales[:2, 1] = np.array([9.0, 8.0], dtype=np.float32)
    state.recent_inventory_inflow[:2, 1] = state.recent_purchases[:2, 1]

    goods = {item.good_id: item for item in compute_good_snapshots(state=state, backend=engine.backend, limit=None)}

    assert goods[0].monetary_score == 0.0
    assert goods[0].value_weighted_monetary_score == 0.0
    assert goods[1].monetary_score > 0.0
    assert goods[1].value_weighted_monetary_score > 0.0


def test_exchange_media_score_requires_relative_tce_and_local_circulation() -> None:
    config = SimulationConfig(
        population=4,
        goods=2,
        acquaintances=2,
        active_acquaintances=2,
        demand_candidates=1,
        supply_candidates=1,
    )
    engine = SimulationEngine.create(config=config, backend_name="numpy")
    state = engine.state

    state.role[...] = ROLE_RETAILER
    state.purchase_price[...] = 1.0
    state.sales_price[...] = 1.0
    state.stock[...] = 0.0
    state.recent_purchases[...] = 0.0
    state.recent_sales[...] = 0.0
    state.recent_inventory_inflow[...] = 0.0
    state.recent_purchase_value[...] = 0.0
    state.recent_sales_value[...] = 0.0
    state.recent_inventory_inflow_value[...] = 0.0
    state.friend_purchased[...] = 0.0
    state.friend_sold[...] = 0.0
    state.friend_id[...] = 0

    # Good 0 circulates broadly and absorbs TCE relative to its own need scale.
    state.market.elastic_need[...] = np.array([1.0, 100.0], dtype=np.float32)
    state.market.periodic_tce_cost[...] = np.array([20.0, 0.0], dtype=np.float32)
    state.stock[:, 0] = 100.0
    state.recent_purchases[:, 0] = 10.0
    state.recent_sales[:, 0] = 8.0
    state.recent_inventory_inflow[:, 0] = state.recent_purchases[:, 0]
    state.friend_purchased[:, 0, 0] = 1.0
    state.friend_sold[:, 1, 0] = 1.0

    # Good 1 can still look like ordinary retailer flow, but it has no TCE
    # loss relative to consumption need and no broad local circulation signal.
    state.stock[:, 1] = 1000.0
    state.recent_purchases[:, 1] = 1000.0
    state.recent_sales[:, 1] = 800.0
    state.recent_inventory_inflow[:, 1] = state.recent_purchases[:, 1]

    goods = {item.good_id: item for item in compute_good_snapshots(state=state, backend=engine.backend, limit=None)}

    assert goods[0].exchange_media_score > 0.0
    assert goods[0].relative_tce_loss > goods[1].relative_tce_loss
    assert goods[0].network_circulation_breadth > goods[1].network_circulation_breadth
    assert goods[0].excess_stock_breadth > 0.0
    assert goods[0].round_trip_breadth > 0.0
    assert goods[0].consumer_flow_share == 0.0
    assert goods[0].merchant_round_trip_breadth > 0.0
    assert goods[0].seller_specialization_score > 0.0
    assert goods[0].intermediation_purity_score > 0.0
    assert goods[1].monetary_score > 0.0
    assert goods[1].exchange_media_score == 0.0
    assert goods[1].intermediation_purity_score == 0.0


def test_exchange_media_score_does_not_require_retailer_role() -> None:
    config = SimulationConfig(
        population=4,
        goods=1,
        acquaintances=2,
        active_acquaintances=2,
        demand_candidates=1,
        supply_candidates=1,
    )
    engine = SimulationEngine.create(config=config, backend_name="numpy")
    state = engine.state

    state.role[...] = ROLE_CONSUMER
    state.purchase_price[...] = 1.0
    state.sales_price[...] = 1.0
    state.stock[...] = 100.0
    state.recent_purchases[...] = 10.0
    state.recent_sales[...] = 8.0
    state.recent_inventory_inflow[...] = state.recent_purchases
    state.recent_purchase_value[...] = 0.0
    state.recent_sales_value[...] = 0.0
    state.recent_inventory_inflow_value[...] = 0.0
    state.friend_purchased[...] = 0.0
    state.friend_sold[...] = 0.0
    state.friend_id[...] = 0
    state.friend_purchased[:, 0, 0] = 1.0
    state.friend_sold[:, 1, 0] = 1.0
    state.market.elastic_need[...] = 1.0
    state.market.periodic_tce_cost[...] = 20.0

    goods = compute_good_snapshots(state=state, backend=engine.backend, limit=None)

    assert goods[0].monetary_score == 0.0
    assert goods[0].value_weighted_monetary_score == 0.0
    assert goods[0].exchange_media_score > 0.0
    assert goods[0].consumer_flow_share == 1.0
    assert goods[0].round_trip_turnover_share > 0.0


def test_local_liquidity_reserve_diagnostics_require_local_friend_evidence() -> None:
    config = SimulationConfig(
        population=4,
        goods=2,
        acquaintances=2,
        active_acquaintances=2,
        demand_candidates=1,
        supply_candidates=1,
        experimental_exchange_media_reserve_min_acceptance=1.0,
    )
    engine = SimulationEngine.create(config=config, backend_name="numpy")
    state = engine.state

    state.friend_id[...] = 0
    state.friend_sold[...] = 0.0
    state.transparency[...] = 1.0
    state.recent_purchases[...] = 0.0
    state.recent_sales[...] = 0.0
    state.recent_inventory_inflow[...] = 0.0
    state.recent_production[...] = 0.0
    state.purchase_price[...] = 1.0
    state.sales_price[...] = 1.0

    # Global-looking own flow alone is not enough: the reserve diagnostic must
    # be activated by directly observed friend acceptance.
    state.recent_purchases[:, 0] = 100.0
    state.recent_sales[:, 0] = 90.0
    goods_without_local_evidence = {
        item.good_id: item
        for item in compute_good_snapshots(state=state, backend=engine.backend, config=config, limit=None)
    }
    assert goods_without_local_evidence[0].local_liquidity_score == 0.0
    assert goods_without_local_evidence[0].exchange_media_reserve_score == 0.0
    assert goods_without_local_evidence[0].endogenous_standardization_score == 0.0

    state.friend_sold[:, 0, 0] = 10.0
    goods_with_local_evidence = {
        item.good_id: item
        for item in compute_good_snapshots(state=state, backend=engine.backend, config=config, limit=None)
    }

    assert goods_with_local_evidence[0].local_liquidity_score > 0.0
    assert goods_with_local_evidence[0].local_liquidity_acceptance_breadth > 0.0
    assert goods_with_local_evidence[0].local_liquidity_visible_acceptance > 0.0
    assert goods_with_local_evidence[0].exchange_media_reserve_score > 0.0
    assert goods_with_local_evidence[0].exchange_media_reserve_gap > 0.0
    assert goods_with_local_evidence[0].local_product_experience_score > 0.0
    assert goods_with_local_evidence[0].seller_breadth_reputation_score > 0.0
    assert goods_with_local_evidence[0].top_seller_breadth_share == pytest.approx(0.5)
    assert goods_with_local_evidence[0].endogenous_standardization_score > 0.0
    assert goods_with_local_evidence[0].seller_specialization_score > 0.0
    assert goods_with_local_evidence[0].top_seller_specialization_share == pytest.approx(1.0)


def test_exchange_media_reserve_diagnostic_obeys_spread_gate() -> None:
    config = SimulationConfig(
        population=4,
        goods=1,
        acquaintances=2,
        active_acquaintances=2,
        demand_candidates=1,
        supply_candidates=1,
        experimental_exchange_media_reserve_min_acceptance=1.0,
    )
    engine = SimulationEngine.create(config=config, backend_name="numpy")
    state = engine.state

    state.friend_id[...] = 0
    state.friend_sold[:, 0, 0] = 10.0
    state.transparency[...] = 1.0
    state.recent_purchases[:, 0] = 10.0
    state.recent_sales[:, 0] = 8.0
    state.recent_inventory_inflow[:, 0] = 10.0
    state.recent_production[:, 0] = 0.0
    state.purchase_price[:, 0] = 2.0
    state.sales_price[:, 0] = 1.0

    goods = compute_good_snapshots(state=state, backend=engine.backend, config=config, limit=None)

    assert goods[0].local_liquidity_score > 0.0
    assert goods[0].exchange_media_reserve_score == 0.0
    assert goods[0].exchange_media_spread_ok_share == 0.0


def test_living_standard_preserves_original_basket_floor() -> None:
    config = SimulationConfig(
        population=1,
        goods=2,
        acquaintances=1,
        active_acquaintances=1,
        demand_candidates=1,
        supply_candidates=1,
    )
    engine = SimulationEngine.create(config=config, backend_name="numpy")
    state = engine.state

    # Elastic demand is discretionary: the original basket remains the floor.
    state.base_need[0] = np.array([1.0, 1.0], dtype=np.float32)
    state.market.elastic_need[...] = np.array([2.0, 0.0], dtype=np.float32)
    state.needs_level[0] = 1.0
    state.need[0] = 0.0

    snapshot = compute_inequality_snapshot(state=state, backend=engine.backend, config=config)

    assert snapshot.living_standard_mean == pytest.approx(1.0)
    assert snapshot.fixed_basket_living_standard_mean == pytest.approx(1.0)
    assert snapshot.fixed_basket_living_standard_median == pytest.approx(1.0)
    assert snapshot.substitution_lift_mean == pytest.approx(1.0)

    state.needs_level[0] = 2.0
    state.need[0] = 0.0
    snapshot = compute_inequality_snapshot(state=state, backend=engine.backend, config=config)

    assert snapshot.living_standard_mean == pytest.approx(2.0)
    assert snapshot.fixed_basket_living_standard_mean == pytest.approx(1.0)
    assert snapshot.substitution_lift_mean == pytest.approx(2.0)


def test_planner_capacity_bounds_are_reported_as_diagnostics() -> None:
    config = SimulationConfig(
        population=2,
        goods=2,
        acquaintances=1,
        active_acquaintances=1,
        demand_candidates=1,
        supply_candidates=1,
    )
    engine = SimulationEngine.create(config=config, backend_name="numpy")
    state = engine.state

    state.base_need[...] = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    state.market.elastic_need[...] = np.array([1.0, 1.0], dtype=np.float32)
    state.efficiency[...] = np.array([[10.0, 1.0], [1.0, 10.0]], dtype=np.float32)

    snapshot = compute_inequality_snapshot(state=state, backend=engine.backend, config=config)

    assert snapshot.fixed_basket_capacity_upper_bound >= snapshot.fixed_basket_capacity_greedy_bound
    assert snapshot.elastic_basket_capacity_upper_bound >= snapshot.elastic_basket_capacity_greedy_bound
    assert snapshot.fixed_basket_capacity_greedy_bound > 0.0
    assert snapshot.elastic_basket_capacity_greedy_bound > 0.0
