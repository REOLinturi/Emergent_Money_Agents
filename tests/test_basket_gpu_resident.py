from __future__ import annotations

import copy

import numpy as np
import pytest

from emergent_money.agent_wave_gpu import numpy_rankings
from emergent_money.agent_wave_probe import compare_states
from emergent_money.basket_gpu_resident import GpuResidentBasket, INVALID, numpy_first_eligible
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module


@pytest.fixture
def native():
    module = _load_native_search_module()
    if module is None or not hasattr(module, 'probe_basket_workspace'):
        pytest.skip('Requires read-only workspace export')
    return module


@pytest.fixture(scope='module')
def cuda():
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('No CUDA runtime')
    return cp


def workspace(native, goods=24, friends=8):
    engine = SimulationEngine.create(SimulationConfig(population=24, goods=goods,
        acquaintances=friends, active_acquaintances=friends, demand_candidates=goods,
        supply_candidates=goods))
    rng = np.random.default_rng(7)
    engine.state.role[:] = rng.choice([10, 11, 12], size=engine.state.role.shape)
    engine.state.purchase_price[:] = np.exp(rng.uniform(-4, 4, engine.state.role.shape))
    engine.state.sales_price[:] = np.exp(rng.uniform(-4, 4, engine.state.role.shape))
    engine.state.transparency[:] = rng.uniform(0.02, 1, engine.state.transparency.shape)
    engine.state.friend_id[0] = np.arange(1, friends + 1)
    engine.state.friend_id[0, ::3] = -1
    engine.state.stock[:] = rng.uniform(0, 10, engine.state.stock.shape) * engine.state.base_need
    before = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    data = native.probe_basket_workspace(engine, 0, include_rankings=True)
    assert not compare_states(before, engine)['mismatches']
    return engine, data


def test_exported_workspace_matches_every_native_rank_and_is_owned(native):
    engine, data = workspace(native)
    expected = native.probe_basket_score_rankings(engine, [0], packed_scores=True)
    actual = numpy_rankings(data['packed'], 1, data['goods'], data['friends'])
    for left, right in zip(expected, actual):
        assert np.array_equal(left, right)
    assert np.array_equal(data['keys'], expected[1])
    for field in ('packed', 'own', 'supply', 'accept'):
        data[field][:] = 0
    assert engine.state.purchase_price.max() > 0
    without = native.probe_basket_workspace(engine, 0)
    assert 'keys' not in without and 'offsets' not in without
    assert without['packed'].max() > 0


@pytest.mark.parametrize('goods,friends', [(1, 1), (24, 8), (100, 20), (129, 20)])
def test_resident_cuda_matches_full_ranking_with_live_masks_and_frontiers(native, cuda, goods, friends):
    _, data = workspace(native, goods, friends)
    gpu = GpuResidentBasket(data['packed'], goods, friends)
    rng = np.random.default_rng(19)
    frontiers = np.zeros(goods, np.uint64)
    for _ in range(12):
        own = rng.random(goods) > 0.3
        supply = rng.random(goods * friends) > 0.3
        accept = rng.random(goods * friends) > 0.3
        forbidden = rng.random(goods * goods) < 0.1
        expected = numpy_first_eligible(data['offsets'], data['keys'], goods, friends,
            own, supply, accept, forbidden, frontiers)
        actual = gpu.first_eligible(own, supply, accept, forbidden, frontiers)
        assert np.array_equal(expected, actual)
        found = actual != INVALID
        frontiers[found] = actual[found] + np.uint64(1)
    assert gpu.metadata['answer_bytes'] == goods * 8
    assert gpu.stats['returned_bytes'] == 12 * goods * 8


def test_exhausted_offer_returns_after_replenishment_and_cursor_reset(native, cuda):
    _, data = workspace(native)
    goods, friends = data['goods'], data['friends']
    gpu = GpuResidentBasket(data['packed'], goods, friends)
    own = np.ones(goods, np.bool_)
    peer = np.ones(goods * friends, np.bool_)
    first = gpu.first_eligible(own, peer, peer)
    own[:] = False
    assert np.all(gpu.first_eligible(own, peer, peer) == INVALID)
    own[:] = True
    assert np.array_equal(first, gpu.first_eligible(own, peer, peer))
    frontiers = np.full(goods, INVALID, np.uint64)
    assert np.all(gpu.first_eligible(own, peer, peer, frontiers=frontiers) == INVALID)
    assert np.array_equal(first, gpu.first_eligible(own, peer, peer,
        frontiers=np.zeros(goods, np.uint64)))


def test_ties_missing_contacts_and_no_positive_candidates(native, cuda):
    engine, data = workspace(native)
    engine.state.purchase_price[:] = 2
    engine.state.sales_price[:] = 1
    engine.state.role[:] = 11
    engine.state.transparency[:] = 1
    data = native.probe_basket_workspace(engine, 0, include_rankings=True)
    goods, friends = data['goods'], data['friends']
    own, peer = np.ones(goods, np.bool_), np.ones(goods * friends, np.bool_)
    gpu = GpuResidentBasket(data['packed'], goods, friends)
    expected = numpy_first_eligible(data['offsets'], data['keys'], goods, friends, own, peer, peer)
    assert np.array_equal(expected, gpu.first_eligible(own, peer, peer))
    engine.state.friend_id[0] = -1
    data = native.probe_basket_workspace(engine, 0)
    gpu = GpuResidentBasket(data['packed'], goods, friends)
    assert np.all(gpu.first_eligible(own, peer, peer) == INVALID)


def test_workspace_budget_and_mask_precision_fail_closed(native, cuda):
    _, data = workspace(native)
    with pytest.raises(ValueError, match='budget'):
        GpuResidentBasket(data['packed'], 24, 8, max_cells=1)
    gpu = GpuResidentBasket(data['packed'], 24, 8)
    with pytest.raises(ValueError, match='bool'):
        gpu.first_eligible(np.ones(24, np.float32), data['supply'], data['accept'])
    with pytest.raises(ValueError, match='frontiers'):
        gpu.first_eligible(data['own'], data['supply'], data['accept'], frontiers=np.zeros(24, np.float32))


def test_finite_inputs_with_nan_score_fail_both_validation_boundaries(native, cuda):
    _, data = workspace(native)
    gpu = GpuResidentBasket(data['packed'], data['goods'], data['friends'])
    g, f = data['goods'], data['friends']
    packed = np.ones((3+5*f)*g, np.float32)
    packed[:g] = 1e-6
    packed[g:2*g] = 1e38
    packed[2*g:3*g] = 11
    for friend in range(f):
        start = (3+5*friend)*g
        packed[start:start+g] = 1e38
        packed[start+g:start+2*g] = 1e-6
        packed[start+2*g:start+3*g] = 11
    device = cuda.asarray(packed)
    with pytest.raises(FloatingPointError, match='NaN score'):
        gpu._rebuild_scores(device)
    gpu._rebuild_scores(device, validate_on_host=False)
    control = cuda.empty(5, cuda.int32)
    gpu.initialize_score_control(control)
    np.testing.assert_array_equal(cuda.asnumpy(control), [0, 0, 1, 1, 1])
    gpu._rebuild_scores(cuda.asarray(data['packed']), validate_on_host=False)
    gpu.initialize_score_control(control)
    np.testing.assert_array_equal(cuda.asnumpy(control), np.zeros(5, np.int32))
