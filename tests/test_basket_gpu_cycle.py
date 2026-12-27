from dataclasses import replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS, compare_states
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from test_basket_gpu_population import clone, network_engine
from test_basket_gpu_session import cuda, fixture_engine, native


def assert_market_scalars(actual, expected):
    for name in ('price_average', 'total_cost_of_tce_in_time', 'total_cost_of_spoilage_in_time',
                 'total_stock_previous', 'losers'):
        assert getattr(actual.state.market, name) == getattr(expected.state.market, name), name


@pytest.mark.parametrize('population,goods', [(9, 1), (17, 3), (127, 8), (128, 17),
    (129, 30), (513, 100), (10000, 3), (10000, 100)])
@pytest.mark.parametrize('elasticity', [0, 1, 2])
def test_market_close_matches_numpy_reduction_order(native, cuda, population, goods, elasticity):
    config = replace(fixture_engine(goods=goods).config, population=population,
        price_demand_elasticity=elasticity, experimental_standardization_mode='none')
    engine = SimulationEngine.create(config)
    s, m, rng = engine.state, engine.state.market, np.random.default_rng(41)
    s.produced_this_period[:] = 10**rng.uniform(-5, 7, s.stock.shape)
    s.efficiency[:] = 10**rng.uniform(-2, 5, s.stock.shape)
    s.role[:] = rng.integers(10, 13, s.role.shape)
    s.period_time_debt[:] = rng.uniform(-2.5, .5, population)*config.cycle_time_budget
    m.average_price[:] = 10**rng.uniform(-3, 1, goods)
    m.recent_production[:] = 10**rng.uniform(-4, 8, goods)
    m.periodic_tce_cost[:] = rng.uniform(0, 1000, goods)
    m.periodic_spoilage[:] = rng.uniform(0, 1000, goods)
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    LegacyCycleRunner(oracle)._evaluate_market_prices()
    oracle.state.market.losers = int(np.count_nonzero(
        oracle.state.period_time_debt < -config.cycle_time_budget))
    gpu.close_market()
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert_market_scalars(actual, oracle)


@pytest.mark.parametrize('subnormal_memory', [False, True])
def test_market_close_zero_output_and_small_memory(native, cuda, subnormal_memory):
    engine = fixture_engine()
    engine.state.produced_this_period[:] = 0
    engine.state.market.recent_production[:] = (
        np.nextafter(np.float32(0), np.float32(1)) if subnormal_memory else 0)
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    LegacyCycleRunner(oracle)._evaluate_market_prices()
    gpu.close_market()
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert_market_scalars(actual, oracle)


@pytest.mark.parametrize('seed', [19, 23, 2009])
@pytest.mark.parametrize('goods', [3, 24, 100])
@pytest.mark.parametrize('mode', ['legacy-volume', 'recent-count'])
def test_complete_cycles_match_rust_state_counters_and_history(native, cuda, seed, goods, mode):
    engine = network_engine(seed, goods=goods)
    engine.config = replace(engine.config, experimental_transparency_learning_mode=mode,
        experimental_storage_class_mode='mod3', experimental_endogenous_standardization_strength=.5)
    engine.cycle = 3000
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    for _ in range(3):
        expected, actual_snapshot = oracle.step(), gpu.step()
        actual = gpu.export_engine()
        assert not compare_states(actual, oracle)['mismatches']
        assert_market_scalars(actual, oracle)
        assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
        assert actual_snapshot == expected
        assert actual.cycle == oracle.cycle and actual.history == oracle.history


def test_reset_matches_normal_cycle_reset(native, cuda):
    engine = fixture_engine()
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    LegacyCycleRunner(oracle)._reset_cycle_state()
    gpu.reset_cycle()
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert_market_scalars(actual, oracle)
    assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)


def test_invalid_complete_cycle_contract_fails_before_reset(native, cuda):
    engine = fixture_engine()
    engine.config = replace(engine.config, legacy_extra_demand_round=True)
    gpu = ResidentBasketPopulation(engine)
    with pytest.raises(ValueError, match='without extra rounds'):
        gpu.step()
    assert not compare_states(gpu.export_engine(), engine)['mismatches']


def test_completed_gpu_checkpoint_can_resume_on_protected_rust(native, cuda, tmp_path):
    from emergent_money.long_run import load_checkpoint, save_checkpoint
    oracle = network_engine()
    gpu = ResidentBasketPopulation(clone(oracle))
    for _ in range(2):
        assert gpu.step() == oracle.step()
    save_checkpoint(gpu.export_engine(), tmp_path, compressed=False)
    resumed = load_checkpoint(tmp_path)
    assert resumed.step() == oracle.step()
    assert not compare_states(resumed, oracle)['mismatches']
    assert_market_scalars(resumed, oracle)
    assert resumed.history == oracle.history


def test_reporting_failure_invalidates_owner(native, cuda, monkeypatch):
    gpu = ResidentBasketPopulation(network_engine())
    def fail(*args, **kwargs):
        raise RuntimeError('report failed')
    monkeypatch.setattr(SimulationEngine, 'snapshot_metrics', fail)
    with pytest.raises(RuntimeError, match='report failed'):
        gpu.step()
    with pytest.raises(RuntimeError, match='re-import'):
        gpu.export_engine()


@pytest.mark.parametrize('deferred', [False, True])
def test_score_validation_location_preserves_complete_cycles(native, cuda, deferred):
    oracle = network_engine()
    gpu = ResidentBasketPopulation(clone(oracle), defer_score_validation=deferred)
    for _ in range(2):
        assert gpu.step() == oracle.step()
        actual = gpu.export_engine()
        assert not compare_states(actual, oracle)['mismatches']
        assert_market_scalars(actual, oracle)
        assert actual.history == oracle.history

