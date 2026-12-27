from __future__ import annotations

import copy

import numpy as np
import pytest

from emergent_money.agent_wave_gpu import GpuWaveScorer, numpy_rankings, validate_packed
from emergent_money.agent_wave_probe import COUNTERS, compare_states, run_probe_cycle
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module


@pytest.fixture
def native():
    module = _load_native_search_module()
    if module is None or not hasattr(module, 'probe_basket_score_rankings'):
        pytest.skip('Requires isolated GPU score-provider native build')
    return module


@pytest.fixture(scope='module')
def gpu():
    cp = pytest.importorskip('cupy')
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('No CUDA runtime/device')
    if not available:
        pytest.skip('No CUDA device')
    return GpuWaveScorer(max_tile_cells=4096)


def config(seed=2009, goods=12):
    return SimulationConfig(population=24, goods=goods, acquaintances=8,
        active_acquaintances=8, demand_candidates=goods, supply_candidates=goods, seed=seed,
        experimental_native_stage_math=True, experimental_agent_basket_planning=True,
        experimental_session_replan_after_trade=True, experimental_aspirational_stock_target=2.0,
        experimental_local_liquidity_stock_bias=1.0, experimental_transparency_learning_mode='recent-count')


def varied_quotes(seed):
    engine = SimulationEngine.create(config(seed))
    rng = np.random.default_rng(seed)
    for agent in range(engine.config.population):
        engine.state.friend_id[agent] = rng.choice(
            [other for other in range(engine.config.population) if other != agent], size=8, replace=False)
    engine.state.role[:] = rng.choice([10, 11, 12], size=engine.state.role.shape)
    engine.state.purchase_price[:] = np.exp(rng.uniform(-6, 6, engine.state.purchase_price.shape))
    engine.state.sales_price[:] = np.exp(rng.uniform(-6, 6, engine.state.sales_price.shape))
    engine.state.transparency[:] = rng.uniform(0.001, 1, engine.state.transparency.shape)
    return engine


@pytest.mark.parametrize('seed', [2009, 2011, 2013])
def test_numpy_provider_matches_native_complete_rankings(native, seed):
    engine = varied_quotes(seed)
    left = native.probe_basket_score_rankings(engine, list(range(24)))
    right = native.probe_basket_score_rankings(engine, list(range(24)), numpy_rankings)
    assert all(np.array_equal(a, b) for a, b in zip(left, right))


@pytest.mark.parametrize('seed', [2009, 2011, 2013])
def test_cuda_matches_native_complete_rankings_including_tiled_rows(native, gpu, seed):
    engine = varied_quotes(seed)
    left = native.probe_basket_score_rankings(engine, list(range(24)))
    right = native.probe_basket_score_rankings(engine, list(range(24)), gpu)
    assert all(np.array_equal(a, b) for a, b in zip(left, right))
    assert gpu.stats['tiles'] > 1
    assert gpu.stats['peak_tile_cells'] <= 4096


def test_cuda_and_native_ties_and_missing_reciprocal_links_match(native, gpu):
    engine = varied_quotes(17)
    engine.state.purchase_price[:] = 2
    engine.state.sales_price[:] = 1
    engine.state.role[:] = 11
    engine.state.transparency[:] = 1
    engine.state.friend_id[1:] = -1
    engine.state.friend_id[0] = np.arange(1, 9)
    left = native.probe_basket_score_rankings(engine, [0, 1])
    right = native.probe_basket_score_rankings(engine, [0, 1], gpu)
    assert all(np.array_equal(a, b) for a, b in zip(left, right))


def test_missing_friends_are_skipped_before_extreme_arithmetic(native, gpu):
    engine = varied_quotes(17)
    engine.state.friend_id[:] = -1
    engine.state.role[:] = 11
    engine.state.purchase_price[:] = np.float32(1e-30)
    engine.state.sales_price[:] = np.float32(1e38)
    expected = native.probe_basket_score_rankings(engine, [0, 1])
    assert expected[1].size == 0
    for provider in (numpy_rankings, gpu):
        actual = native.probe_basket_score_rankings(engine, [0, 1], provider)
        assert all(np.array_equal(a, b) for a, b in zip(expected, actual))


@pytest.mark.parametrize('mode,oracle', [('ordered-gpu', 'sequential'),
                                        ('staggered-gpu', 'staggered-events')])
@pytest.mark.parametrize('seed', [2009, 2011, 2013])
def test_gpu_score_waves_preserve_full_state_and_accounting(native, gpu, monkeypatch, mode, oracle, seed):
    monkeypatch.setattr('emergent_money.agent_wave_gpu.default_scorer', lambda: gpu)
    initial = SimulationEngine.create(config(seed))
    for _ in range(50):
        initial.step()
    reference = SimulationEngine(initial.config, initial.backend, copy.deepcopy(initial.state))
    candidate = SimulationEngine(initial.config, initial.backend, copy.deepcopy(initial.state))
    reference.cycle = candidate.cycle = initial.cycle
    for _ in range(12):
        left, reference_stats = run_probe_cycle(reference, oracle, width=8)
        right, stats = run_probe_cycle(candidate, mode, width=8)
        assert not compare_states(reference, candidate)['mismatches']
        assert left == right
        assert all(getattr(reference, name) == getattr(candidate, name) for name in COUNTERS)
        assert stats['gpu']['calls'] > 0
        assert stats['physical_balance_residual'] == reference_stats['physical_balance_residual']
        # Existing consumption exchange clips sub-minimum residual needs to
        # zero. Fulfilled_need_total counts that amount without physical goods.
        clipping_bound = candidate.config.population * candidate.config.goods * candidate.config.min_trade_quantity
        assert abs(stats['physical_balance_residual']) <= clipping_bound + right.production_total * 1e-5


def test_provider_receives_only_immutable_local_quote_fields(native):
    engine = varied_quotes(19)
    seen = []

    def record(packed, agents, goods, friends):
        seen.append(np.array(packed, copy=True))
        # Mutation of owned transfer data must not mutate the simulation.
        result = numpy_rankings(packed, agents, goods, friends)
        packed[:] = 0
        return result

    before = copy.deepcopy(engine.state)
    native.probe_basket_score_rankings(engine, [0], record)
    other = SimulationEngine(engine.config, engine.backend, before)
    assert not compare_states(other, engine)['mismatches']
    engine.state.stock[:] = 1e9
    engine.state.need[:] = 1e8
    engine.state.recent_sales[:] = 1e7
    native.probe_basket_score_rankings(engine, [0], record)
    assert np.array_equal(seen[0], seen[1])


@pytest.mark.parametrize('bad', ['offsets', 'diagonal', 'duplicate', 'negative', 'unsorted'])
def test_malformed_provider_rankings_are_rejected(native, bad):
    engine = varied_quotes(23)

    def invalid(packed, agents, goods, friends):
        offsets = np.zeros(agents * goods + 1, dtype=np.uint64)
        key = (np.uint64(~np.float32(1).view(np.uint32)) << np.uint64(32)) | np.uint64(1)
        keys = np.array([key], dtype=np.uint64)
        offsets[1:] = 1
        if bad == 'offsets':
            offsets[0] = 1
        elif bad == 'diagonal':
            keys[0] = key & np.uint64(0xffffffff00000000)
        elif bad == 'duplicate':
            keys = np.array([key, key], np.uint64)
            offsets[1:] = 2
        elif bad == 'negative':
            keys[0] = np.uint64(~np.float32(-1).view(np.uint32)) << np.uint64(32) | np.uint64(1)
        else:
            keys = np.array([key + np.uint64(1), key], np.uint64)
            offsets[1:] = 2
        return offsets, keys

    with pytest.raises(ValueError):
        native.probe_basket_score_rankings(engine, [0], invalid)


def test_packed_inputs_reject_precision_changes_and_nonfinite_values():
    with pytest.raises(ValueError):
        validate_packed(np.zeros(8, np.float64), 1, 1, 1)
    with pytest.raises(ValueError):
        validate_packed(np.full(8, np.nan, np.float32), 1, 1, 1)


@pytest.mark.parametrize('goods,friends', [(1, 1), (33, 30), (100, 100), (129, 40)])
def test_gpu_retains_all_rows_and_ties_at_large_dimensions(gpu, goods, friends):
    scorer = GpuWaveScorer(max_tile_cells=65536)
    rng = np.random.default_rng(2017)
    packed = rng.uniform(0.1, 3, (3, 3 + 5 * friends, goods)).astype(np.float32)
    packed[:, 2] = 11
    packed[:, 5::5] = 11
    left = numpy_rankings(packed.reshape(-1), 3, goods, friends)
    right = scorer(packed.reshape(-1), 3, goods, friends)
    assert all(np.array_equal(a, b) for a, b in zip(left, right))
    packed.fill(1)
    packed[:, 0] = 2
    packed[:, 3::5] = 2
    left = numpy_rankings(packed.reshape(-1), 3, goods, friends)
    right = scorer(packed.reshape(-1), 3, goods, friends)
    assert all(np.array_equal(a, b) for a, b in zip(left, right))
    assert scorer.stats['peak_tile_cells'] <= 65536


def test_gpu_empty_batch_and_nonpositive_scores(gpu):
    offsets, keys = gpu(np.empty(0, np.float32), 0, 12, 8)
    assert offsets.tolist() == [0] and keys.size == 0
    packed = np.ones((1, 43, 12), np.float32)
    offsets, keys = gpu(packed.reshape(-1), 1, 12, 8)
    assert np.all(offsets == 0) and keys.size == 0


def test_cuda_preserves_subnormal_and_extreme_float32_score_keys(gpu):
    packed = np.ones((1, 3 + 5 * 8, 12), np.float32)
    packed[:, 2] = 11
    packed[:, 5::5] = 11
    packed[:, 0] = np.exp(np.linspace(-35, 35, 12, dtype=np.float32))
    packed[:, 1] = np.exp(np.linspace(35, -35, 12, dtype=np.float32))
    packed[:, 3::5] = np.float32(1e-20)
    packed[:, 4::5] = np.float32(1e20)
    left = numpy_rankings(packed.reshape(-1), 1, 12, 8)
    right = gpu(packed.reshape(-1), 1, 12, 8)
    assert all(np.array_equal(a, b) for a, b in zip(left, right))


def test_balance_residual_shrinks_when_reference_need_clipping_threshold_is_small(native):
    from dataclasses import replace
    engine = SimulationEngine.create(replace(config(), min_trade_quantity=1e-6))
    for _ in range(50):
        engine.step()
    for _ in range(5):
        _, stats = run_probe_cycle(engine, 'sequential')
        assert abs(stats['physical_balance_relative_error']) < 1e-5
