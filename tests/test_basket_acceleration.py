from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import numpy as np

from emergent_money.agent_wave_probe import (
    COUNTERS, compare_states, health_checks, native_events, run_probe_cycle,
)
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module


def configuration(seed=2009, **changes):
    config = SimulationConfig(
        population=48, goods=24, acquaintances=12, active_acquaintances=12,
        demand_candidates=24, supply_candidates=24, seed=seed,
        experimental_native_stage_math=True, experimental_agent_basket_planning=True,
        experimental_session_replan_after_trade=True,
        experimental_aspirational_stock_target=2.0,
        experimental_local_liquidity_stock_bias=1.0,
        experimental_exchange_media_reserve_bias=0.5,
        experimental_transparency_learning_mode='recent-count',
        experimental_endogenous_standardization_strength=0.5,
    )
    return replace(config, **changes)


@pytest.fixture(autouse=True)
def require_optimized_native():
    native = _load_native_search_module()
    if native is None or not hasattr(native, 'run_basket_agent_events') or 'target_cache' not in (native.run_basket_agent_events.__text_signature__ or ''):
        pytest.skip('Requires the isolated search-acceleration native build')


def clone(engine):
    other = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    other.cycle = engine.cycle
    other.history = list(engine.history)
    return other


@pytest.mark.parametrize('seed', [2009, 2011, 2013])
@pytest.mark.parametrize('width', [1, 8])
@pytest.mark.parametrize('threshold', [2.0, 1e-8])
@pytest.mark.parametrize('mode', ['ordered-fast', 'ordered-lazy', 'ordered-packed'])
def test_target_cache_and_exact_radix_preserve_full_cycle(seed, width, threshold, mode):
    reference = SimulationEngine.create(configuration(seed,
        experimental_exchange_media_reserve_min_acceptance=threshold))
    candidate = clone(reference)
    hits = 0
    for _ in range(35):
        left, _ = run_probe_cycle(reference, 'sequential')
        right, stats = run_probe_cycle(candidate, mode, width=width)
        assert not compare_states(reference, candidate)['mismatches']
        assert left == right
        assert all(getattr(reference, name) == getattr(candidate, name) for name in COUNTERS)
        hits += stats['target_cache_hits']
    assert hits > 0


@pytest.mark.parametrize('mode', ['ordered-targets', 'ordered-radix', 'ordered-fast', 'ordered-lazy', 'ordered-packed'])
def test_more_than_128_goods_retains_fallback_parity(mode):
    reference = SimulationEngine.create(configuration(population=8, goods=129,
        acquaintances=4, active_acquaintances=4, demand_candidates=129, supply_candidates=129))
    candidate = clone(reference)
    for _ in range(4):
        run_probe_cycle(reference, 'sequential')
        run_probe_cycle(candidate, mode, width=1)
        assert not compare_states(reference, candidate)['mismatches']


@pytest.mark.parametrize('mode', ['ordered-coarse', 'ordered-fine', 'ordered-packed-coarse'])
def test_approximation_changes_ranking_not_physical_or_margin_constraints(mode):
    engine = SimulationEngine.create(configuration())
    for _ in range(40):
        _, stats = run_probe_cycle(engine, mode, width=4)
        checks = health_checks(engine)
        assert not checks['nonfinite_fields']
        assert checks['minimum_stock'] >= 0
        assert checks['minimum_need'] >= 0
        assert checks['retailer_negative_margin_count'] == 0
        # Existing sub-minimum need clipping is part of reported fulfilment.
        bound = engine.config.population * engine.config.goods * engine.config.min_trade_quantity
        assert abs(stats['physical_balance_residual']) < bound + 0.01


@pytest.mark.parametrize('precision', [1, 15, 17, 33])
def test_invalid_rank_precision_is_rejected_without_state_changes(precision):
    engine = SimulationEngine.create(configuration())
    original = clone(engine)
    with pytest.raises(ValueError, match='precision'):
        native_events(engine, [(0, phase) for phase in range(5)], score_lookahead=1,
            search_options=dict(target_cache=True, score_precision=precision))
    assert not compare_states(original, engine)['mismatches']


@pytest.mark.parametrize('scale', [1.0, 1e-20, 1e20])
def test_packed_input_rankings_preserve_every_key_including_missing_contacts(scale):
    engine = SimulationEngine.create(configuration())
    rng = np.random.default_rng(7)
    engine.state.purchase_price[:] = rng.uniform(0.1, 5, engine.state.purchase_price.shape) * scale
    engine.state.sales_price[:] = rng.uniform(0.1, 5, engine.state.sales_price.shape) * scale
    engine.state.role[:] = rng.choice([10, 11, 12], size=engine.state.role.shape)
    engine.state.transparency[:] = rng.uniform(0.5, 1, engine.state.transparency.shape)
    engine.state.friend_id[1, ::2] = -1
    native = _load_native_search_module()
    expected = native.probe_basket_score_rankings(engine, [0, 1, 2])
    actual = native.probe_basket_score_rankings(engine, [0, 1, 2], packed_scores=True)
    assert np.array_equal(expected[0], actual[0])
    assert np.array_equal(expected[1], actual[1])


@pytest.mark.parametrize('seed', [2009, 2011, 2013])
def test_staggered_packed_matches_its_own_phase_oracle(seed):
    reference = SimulationEngine.create(configuration(seed))
    candidate = clone(reference)
    for _ in range(30):
        left, _ = run_probe_cycle(reference, 'staggered-events', width=8)
        right, _ = run_probe_cycle(candidate, 'staggered-packed', width=8)
        assert not compare_states(reference, candidate)['mismatches']
        assert left == right
        assert all(getattr(reference, name) == getattr(candidate, name) for name in COUNTERS)
