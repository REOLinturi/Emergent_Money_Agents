from __future__ import annotations

import copy
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states
from emergent_money.basket_gpu_session import (FIELDS, ResidentBasketSession, capture_session,
    packed_input_arena, specialize_session_source)
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module


@pytest.fixture(scope='module')
def native():
    module = _load_native_search_module()
    if module is None or 'trace' not in (module.run_phenomenon_session_stage.__text_signature__ or ''):
        pytest.skip('Requires traced native session oracle')
    return module


@pytest.fixture(scope='module')
def cuda():
    os.environ.setdefault('CUPY_CACHE_DIR', str(Path(__file__).resolve().parents[1] / 'tmp/wave_gpu_cache'))
    Path(os.environ['CUPY_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
    cp = pytest.importorskip('cupy')
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip('No CUDA device')
    return cp


def test_compile_specialization_preserves_abi_and_explicit_dimensions():
    source = (Path(__file__).resolve().parents[1] /
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    for goods, friends in [(24, 8), (100, 100), (129, 12)]:
        code = specialize_session_source(source, goods, friends)
        assert f'const int G={goods}, F={friends};' in code
        assert 'int runtime_G, int runtime_F, int deal' in code
        assert code.count('basket_session(') == source.count('basket_session(') == 1
        with pytest.raises(ValueError, match='anchors'):
            specialize_session_source(code, goods, friends)
    for dimensions in [(0, 30), (100, -1), (100.5, 30), (True, 30)]:
        with pytest.raises(ValueError, match='positive integers'):
            specialize_session_source(source, *dimensions)


@pytest.mark.parametrize('threads', [64, 128, 256])
@pytest.mark.parametrize('mode', ['random', 'equal-score', 'invalid'])
@pytest.mark.parametrize('native_reduce', [False, True])
def test_integer_minimum_preserves_full_score_slot_key(cuda, threads, mode, native_reduce):
    source = (Path(__file__).resolve().parents[1] /
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    source = source.split('extern "C" __global__ void basket_session(', 1)[0]
    if not native_reduce:
        assert source.count('#if __CUDA_ARCH__ >= 800') == 1
        source = source.replace('#if __CUDA_ARCH__ >= 800', '#if 0')
    source += '''
extern "C" __global__ void minimum_probe(const Key* keys, Key* output, int count) {
    __shared__ Key scratch[256];
    const Key value=threadIdx.x<count?keys[threadIdx.x]:INVALID_KEY;
    const Key result=row_minimum(value,scratch);
    if(threadIdx.x==0) output[0]=result;
}
'''
    kernel = cuda.RawKernel(source, 'minimum_probe', options=('--std=c++17',),
        enable_cooperative_groups=True)
    rng = np.random.default_rng(41)
    keys = rng.integers(0, 2**32, threads, dtype=np.uint64)
    keys |= rng.integers(0, 2**32, threads, dtype=np.uint64) << np.uint64(32)
    if mode == 'equal-score':
        keys = (keys & np.uint64(2**32-1)) | (np.uint64(7) << np.uint64(32))
    elif mode == 'invalid':
        keys[:] = np.iinfo(np.uint64).max
    data, output = cuda.asarray(keys), cuda.empty(1, cuda.uint64)
    for count in sorted({0, 1, 31, 32, 33, threads-1, threads}):
        kernel((1,), (threads,), (data, output, np.int32(count)))
        expected = np.min(keys[:count]) if count else np.iinfo(np.uint64).max
        assert int(cuda.asnumpy(output)[0]) == expected


def fixture_engine(seed=19, goods=24, friends=8, reserve=0.5, pairwise=True):
    config = SimulationConfig(population=friends+5, goods=goods, acquaintances=friends,
        active_acquaintances=friends, demand_candidates=goods, supply_candidates=goods,
        seed=seed, experimental_native_stage_math=True, experimental_agent_basket_planning=True,
        experimental_session_replan_after_trade=True,
        experimental_session_pairwise_offer_exhaustion=pairwise,
        experimental_aspirational_stock_target=2., experimental_local_liquidity_stock_bias=1.,
        experimental_exchange_media_reserve_bias=reserve,
        experimental_exchange_media_reserve_min_acceptance=1e-8,
        experimental_standardization_mode='random', experimental_standardization_strength=0.3)
    engine = SimulationEngine.create(config)
    s, rng = engine.state, np.random.default_rng(seed)
    s.friend_id[0] = np.arange(1, friends+1)
    s.friend_id[0, ::4] = -1
    s.role[:] = rng.choice([10, 11, 12], size=s.role.shape)
    s.needs_level[:] = rng.uniform(1, 3, s.needs_level.shape)
    s.purchase_price[:] = np.exp(rng.uniform(-1, 1, s.purchase_price.shape))
    s.sales_price[:] = np.exp(rng.uniform(-1, 1, s.sales_price.shape))
    s.transparency[:] = rng.uniform(.25, .95, s.transparency.shape)
    effective = s.base_need + np.maximum(s.needs_level[:, None]-1, 0)*s.market.elastic_need
    s.stock[:] = rng.uniform(0, 6, s.stock.shape)*effective
    s.stock_limit[:] = rng.uniform(3, 9, s.stock_limit.shape)*effective
    s.need[:] = rng.uniform(0, 2, s.need.shape)*effective
    for field in ('recent_sales', 'recent_purchases', 'recent_inventory_inflow', 'recent_production'):
        getattr(s, field)[:] = rng.uniform(0, 3, s.stock.shape)*effective
    s.friend_sold[:] = rng.uniform(0, 20, s.friend_sold.shape)
    return engine


def compare_session(engine, native, *, deal=1, chunk=128, threads=256, max_attempts=None,
                    rank_mode='unsorted', blocks=None, warp_rows=False, reused=None, profile_kernels=False):
    before = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    capture = capture_session(engine, 0, native, deal_type=deal, max_attempts=max_attempts)
    gpu = reused.reset(capture) if reused is not None else ResidentBasketSession(
        capture, rank_mode=rank_mode, blocks=blocks, warp_rows=warp_rows)
    actual = gpu.run(attempt_chunk=chunk, threads=threads, profile_kernels=profile_kernels)
    assert not compare_states(before, engine)['mismatches']
    oracle = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    trace = []
    totals = native.run_phenomenon_session_stage(LegacyCycleRunner(oracle), deal,
        np.array([0], np.int32), capture['max_attempts'], trace=trace)
    expected = np.asarray(trace, np.float64).reshape(-1, 10)
    np.testing.assert_array_equal(actual['trace'][:, :7], expected[:, :7])
    np.testing.assert_allclose(actual['trace'][:, 7:], expected[:, 7:], rtol=2e-14, atol=0)
    rows = capture['rows']
    live = np.concatenate(([True], capture['arrays']['ids'] >= 0))
    for i, name in enumerate(FIELDS):
        np.testing.assert_array_equal(actual['local'][i, live], getattr(oracle.state, name)[rows[live]],
            err_msg=f'local field {name}')
    for name, state_name in (('sold', 'friend_sold'), ('purchased', 'friend_purchased'),
                             ('activity', 'friend_activity')):
        np.testing.assert_array_equal(actual[name], getattr(oracle.state, state_name)[0])
    np.testing.assert_array_equal(actual['times'][:, live], np.stack((
        oracle.state.purchase_times[rows[live]], oracle.state.sales_times[rows[live]])))
    np.testing.assert_array_equal(actual['tce'], oracle.state.market.periodic_tce_cost)
    assert tuple(actual['control'][:2]) == totals[:2]
    np.testing.assert_array_equal(actual['totals'], totals[2:4])
    return gpu, actual


def assert_common_pair_list(gpu, cuda):
    own = cuda.asnumpy(gpu.scratch['own'])
    accept = cuda.asnumpy(gpu.scratch['accept']).reshape(-1)
    cells = gpu.goods*gpu.friends
    aligned = (cells+3)//4*4
    actual = cuda.asnumpy(gpu._supply_arena[aligned:].view(cuda.uint32))
    expected = np.flatnonzero(accept & own[np.arange(cells) % gpu.goods].astype(bool))
    assert actual[0] == expected.size
    np.testing.assert_array_equal(np.sort(actual[1:1+actual[0]]), expected)
    inverse = np.full(cells, np.iinfo(np.uint32).max, np.uint32)
    for index, local in enumerate(actual[1:1+actual[0]]):
        inverse[local] = index
    np.testing.assert_array_equal(actual[1+cells:], inverse)


@pytest.mark.parametrize('goods', [3, 24, 100, 129, 257])
@pytest.mark.parametrize('dense', [False, True])
def test_common_list_is_exact_after_live_commits_and_partial_words(native, cuda, goods, dense):
    engine = fixture_engine(goods=goods, friends=8)
    if dense:
        engine.state.role[:] = 11
        engine.state.stock[:] = 3*engine.state.base_need
        engine.state.needs_level[:] = 1
        engine.state.stock_limit[:] = 10*engine.state.base_need
    gpu, _ = compare_session(engine, native, max_attempts=17, chunk=1, threads=64)
    assert_common_pair_list(gpu, cuda)


@pytest.mark.parametrize('seed', [19, 23, 41, 2009, 2011])
@pytest.mark.parametrize('deal', [1, 2])
@pytest.mark.parametrize('rank_mode', ['unsorted', 'sorted'])
def test_device_session_matches_native_every_attempt_and_commit(native, cuda, seed, deal, rank_mode):
    _, actual = compare_session(fixture_engine(seed), native, deal=deal, rank_mode=rank_mode)
    assert actual['control'][0] > 0


@pytest.mark.parametrize('chunk,threads', [(1, 64), (3, 128), (128, 256)])
def test_launch_boundaries_do_not_change_decision_order(native, cuda, chunk, threads):
    compare_session(fixture_engine(), native, chunk=chunk, threads=threads)


def test_optional_kernel_timing_is_observational(native, cuda):
    gpu, _ = compare_session(fixture_engine(), native, chunk=3, profile_kernels=True)
    assert gpu.stats['profiled_kernel_launches'] == gpu.stats['host_launches']
    assert gpu.stats['kernel_dispatch_seconds'] > 0


@pytest.mark.parametrize('blocks', [1, 4])
@pytest.mark.parametrize('rank_mode', ['unsorted', 'sorted'])
def test_warp_and_single_block_scheduling_preserve_reference(native, cuda, blocks, rank_mode):
    compare_session(fixture_engine(), native, blocks=blocks, warp_rows=True, rank_mode=rank_mode)


@pytest.mark.parametrize('goods,friends,reserve,pairwise', [
    (100, 30, 0., True), (100, 100, .5, True), (129, 12, .5, True),
    (24, 8, .5, False), (24, 8, 0., False)])
def test_dimensions_active_reserves_and_offer_replenishment(native, cuda, goods, friends, reserve, pairwise):
    compare_session(fixture_engine(goods=goods, friends=friends, reserve=reserve,
        pairwise=pairwise), native)


@pytest.mark.parametrize('goods', [3, 17, 257])
@pytest.mark.parametrize('threads', [64, 128, 256])
def test_candidate_indices_across_nonpower_dimension_boundaries(native, cuda, goods, threads):
    compare_session(fixture_engine(goods=goods, friends=8), native,
        max_attempts=17, chunk=3, threads=threads)


def test_empty_session_and_attempt_budget(native, cuda):
    engine = fixture_engine()
    engine.state.friend_id[0] = -1
    gpu, actual = compare_session(engine, native)
    assert actual['trace'].shape == (0, 10)
    assert gpu.stats['host_launches'] == 1
    compare_session(fixture_engine(), native, max_attempts=2)


def test_capture_rejects_unsupported_and_nonfinite_inputs_before_gpu(native):
    engine = fixture_engine()
    engine.config = replace(engine.config, experimental_session_candidate_depth=2)
    with pytest.raises(ValueError, match='depth-1'):
        capture_session(engine, 0, native)
    engine = fixture_engine()
    engine.state.friend_id[0, 1] = engine.state.friend_id[0, 2]
    with pytest.raises(ValueError, match='Duplicate'):
        capture_session(engine, 0, native)
    engine = fixture_engine()
    engine.state.stock[0, 0] = np.inf
    with pytest.raises(ValueError, match='finite'):
        capture_session(engine, 0, native)


def test_packed_arena_preserves_dtype_shape_alignment_and_owned_inputs():
    inputs = dict(a=np.arange(7, dtype=np.int32), b=np.arange(6, dtype=np.float64).reshape(2, 3),
        c=np.arange(15, dtype=np.float32).reshape(3, 5)[:, ::2])
    arena, layout = packed_input_arena(inputs)
    for name, (offset, size, dtype, shape) in layout.items():
        assert offset % 8 == 0
        np.testing.assert_array_equal(arena[offset:offset+size].view(dtype).reshape(shape), inputs[name])
    arena[:] = 0
    assert inputs['a'].max() == 6


def test_native_trace_is_observational_and_invalid_destination_fails_before_mutation(native):
    engine = fixture_engine()
    oracle = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    with pytest.raises(ValueError, match='trace must be a list'):
        native.run_phenomenon_session_stage(LegacyCycleRunner(engine), 1,
            np.array([0], np.int32), 100, trace={})
    assert not compare_states(engine, oracle)['mismatches']
    trace = []
    actual = native.run_phenomenon_session_stage(LegacyCycleRunner(engine), 1,
        np.array([0], np.int32), 100, trace=trace)
    expected = native.run_phenomenon_session_stage(LegacyCycleRunner(oracle), 1,
        np.array([0], np.int32), 100)
    assert trace
    assert actual == expected
    assert not compare_states(engine, oracle)['mismatches']


@pytest.mark.parametrize('rank_mode', ['unsorted', 'sorted'])
def test_reused_device_workspace_resets_quotes_histories_frontiers_and_empty_sessions(native, cuda, rank_mode):
    engine = fixture_engine()
    gpu, _ = compare_session(engine, native, rank_mode=rank_mode)
    identities = (gpu.input_arena.data.ptr, gpu.search.keys.data.ptr,
        {name: value.data.ptr for name, value in gpu.scratch.items()})
    empty = fixture_engine(seed=41)
    empty.state.friend_id[0] = -1
    for source, deal in [(fixture_engine(seed=23), 2), (empty, 1),
                         (fixture_engine(seed=2009), 1), (fixture_engine(seed=2011), 2)]:
        compare_session(source, native, deal=deal, reused=gpu)
        assert identities == (gpu.input_arena.data.ptr, gpu.search.keys.data.ptr,
            {name: value.data.ptr for name, value in gpu.scratch.items()})


def test_reuse_rejects_dimension_or_attempt_growth_before_device_mutation(native, cuda):
    gpu, _ = compare_session(fixture_engine(), native, max_attempts=2)
    before = gpu.cp.asnumpy(gpu.input_arena)
    with pytest.raises(ValueError, match='attempt capacity'):
        gpu.reset(capture_session(fixture_engine(seed=23), 0, native, max_attempts=3))
    with pytest.raises(ValueError, match='dimensions'):
        gpu.reset(capture_session(fixture_engine(goods=25), 0, native, max_attempts=2))
    np.testing.assert_array_equal(before, gpu.cp.asnumpy(gpu.input_arena))


def test_failed_device_rescore_cannot_run_a_partially_reset_workspace(native, cuda, monkeypatch):
    gpu, _ = compare_session(fixture_engine(), native)
    rebuild = gpu.search._rebuild_scores
    def fail(device):
        raise FloatingPointError('invalid score')
    monkeypatch.setattr(gpu.search, '_rebuild_scores', fail)
    with pytest.raises(FloatingPointError):
        gpu.reset(capture_session(fixture_engine(seed=23), 0, native))
    with pytest.raises(RuntimeError, match='failed update'):
        gpu.run()
    monkeypatch.setattr(gpu.search, '_rebuild_scores', rebuild)
    compare_session(fixture_engine(seed=41), native, reused=gpu)


@pytest.mark.parametrize('rank_mode', ['unsorted', 'sorted'])
@pytest.mark.parametrize('warp_rows', [False, True])
def test_decayed_subnormal_histories_still_count_as_accepting_contacts(native, cuda, rank_mode, warp_rows):
    engine = fixture_engine()
    engine.state.friend_sold[0] = 0.
    engine.state.friend_sold[0, 1] = np.float32(2.)
    engine.state.friend_sold[0, 2] = np.nextafter(np.float32(0), np.float32(1))
    compare_session(engine, native, rank_mode=rank_mode, warp_rows=warp_rows)


@pytest.mark.parametrize('threads', [64, 128, 256])
@pytest.mark.parametrize('friends', [17, 100])
def test_parallel_observation_widening_preserves_order_and_unknown_contacts(native, cuda, threads, friends):
    engine = fixture_engine(goods=129, friends=friends)
    s = engine.state
    s.stock[:] = 0
    values = np.array([2**60, 1, 0, np.nextafter(np.float32(0), np.float32(1)),
        2**24, 1e-6, 3, np.finfo(np.float32).tiny], dtype=np.float32)
    s.friend_sold[0] = np.resize(values, (friends, 129))
    gpu, result = compare_session(engine, native, threads=threads)
    assert result['control'][0] == 0
    observed = cuda.asnumpy(gpu.scratch['observations'])
    expected = np.zeros_like(observed)
    for good in range(129):
        for friend in range(friends):
            if s.friend_id[0, friend] >= 0:
                expected[good, 0] += 1
                volume = float(s.friend_sold[0, friend, good])
                expected[good, 2] += volume
                if volume > 0:
                    expected[good, 1] += 1
                    expected[good, 3] += float(s.transparency[0, friend, good])
    np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize('goods,friends', [(24, 8), (100, 30), (129, 12)])
@pytest.mark.parametrize('rank_mode', ['unsorted', 'sorted'])
def test_static_dependencies_equal_full_friend_key_or(native, cuda, goods, friends, rank_mode):
    gpu, _ = compare_session(fixture_engine(goods=goods, friends=friends), native,
        rank_mode=rank_mode, max_attempts=3)
    raw = cuda.asnumpy(gpu.search.keys).reshape(goods, friends, goods)
    expected = np.any(raw != np.iinfo(np.uint64).max, axis=1).T.astype(np.uint32)
    np.testing.assert_array_equal(cuda.asnumpy(gpu.scratch['offer_dependencies']).reshape(goods, goods), expected)


@pytest.mark.parametrize('threads', [64, 128, 256])
@pytest.mark.parametrize('rank_mode', ['unsorted', 'sorted'])
def test_global_equal_score_winner_is_first_need_across_warps(native, cuda, threads, rank_mode):
    engine = fixture_engine(goods=129, friends=12, reserve=0)
    engine.config = replace(engine.config, experimental_standardization_strength=0)
    s = engine.state
    s.role[:] = 11
    s.needs_level[:] = 1
    s.purchase_price[:] = 3
    s.sales_price[:] = 1
    s.transparency[:] = 1
    s.stock[:] = 0
    s.stock[0, ::2] = 3*s.base_need[0, ::2]
    s.stock[1:, 1::2] = 3*s.base_need[1:, 1::2]
    s.stock_limit[:] = 10*s.base_need
    s.recent_production[:] = 0
    s.recent_sales[:] = 1
    _, result = compare_session(engine, native, threads=threads, rank_mode=rank_mode)
    assert result['trace'][0, 0] == 1


@pytest.mark.parametrize('initial', [0., float(np.finfo(np.float32).tiny), float(2**24)])
@pytest.mark.parametrize('deal', [1, 2])
def test_independent_accounting_preserves_float32_rounding(native, cuda, initial, deal):
    engine = fixture_engine(reserve=0)
    for field in ('recent_purchase_value', 'recent_sales_value',
                  'recent_inventory_inflow_value', 'sum_period_purchase_value',
                  'sum_period_sales_value'):
        getattr(engine.state, field)[:] = initial
    engine.state.market.periodic_tce_cost[:] = initial
    _, result = compare_session(engine, native, deal=deal, chunk=3, threads=64)
    assert result['control'][1] > 1


@pytest.mark.parametrize('goods', [24, 129])
@pytest.mark.parametrize('pairwise', [False, True])
@pytest.mark.parametrize('attempts', [1, 2])
def test_post_commit_cache_crossings_and_first_trade_reset(native, cuda, goods, pairwise, attempts):
    engine = fixture_engine(goods=goods, friends=12, reserve=0, pairwise=pairwise)
    engine.config = replace(engine.config, experimental_standardization_strength=0,
        initial_transparency=1., trade_rounding_buffer=1e-4)
    s = engine.state
    s.role[:] = 11
    s.needs_level[:] = 1
    s.purchase_price[:] = 3
    s.sales_price[:] = 1
    s.transparency[:] = 1
    s.stock[:] = 0
    s.stock[0, ::2] = 3*s.base_need[0, ::2]
    s.stock[1:, 1::2] = 3*s.base_need[1:, 1::2]
    s.stock[0, 1] = s.base_need[0, 1]+.5
    s.stock[1:, 0] = .5
    s.stock_limit[:] = 10*s.base_need
    s.stock_limit[1:, 1] = 3*s.base_need[1:, 1]
    s.recent_production[:] = 0
    s.recent_sales[:] = 1
    gpu, result = compare_session(engine, native, max_attempts=attempts, chunk=1, threads=64)
    assert_common_pair_list(gpu, cuda)
    assert tuple(result['trace'][0, [0, 2, 3]]) == (1, 0, 0)
    if attempts == 1:
        f = int(result['trace'][0, 1])
        assert not cuda.asnumpy(gpu.scratch['own'])[0]
        assert cuda.asnumpy(gpu.scratch['own'])[1]
        assert cuda.asnumpy(gpu.scratch['supply'])[f, 0]
        assert cuda.asnumpy(gpu.scratch['accept'])[f, 1]
        np.testing.assert_array_equal(cuda.asnumpy(gpu.scratch['dirty']), np.ones(goods, np.uint8))
        np.testing.assert_array_equal(cuda.asnumpy(gpu.scratch['frontiers']), np.zeros(goods, np.uint64))
        expected = np.zeros(goods, np.uint8)
        if not pairwise:
            expected[1:] = 1
        np.testing.assert_array_equal(cuda.asnumpy(gpu.scratch['forbidden'])[:, 0], expected)
