from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS, compare_states
from emergent_money.basket_gpu_actor_driver import (
    TABLES, DeviceActorBasketPopulation, _device_function, actor_driver_source)
from test_basket_gpu_cycle import assert_market_scalars
from test_basket_gpu_population import clone, network_engine
from test_basket_gpu_session import cuda, native


def test_source_transform_rejects_missing_or_changed_independent_anchor():
    with pytest.raises(ValueError, match='function anchor'):
        _device_function('', 'example')
    with pytest.raises(ValueError, match='index anchor'):
        _device_function('extern "C" __global__ void example() { const int i=0; }',
            'example', index=True)
    with pytest.raises(ValueError, match='positive integers'):
        actor_driver_source(0, 3)
    source, hashes = actor_driver_source(24, 8)
    assert source.count('extern "C" __global__') == 1
    assert 'const int G=24, F=8;' in source
    assert len(TABLES) == len({name for name, _, _ in TABLES})
    assert len(hashes) == 6


@pytest.mark.parametrize('goods,friends', [(3, 2), (24, 8), (129, 17)])
@pytest.mark.parametrize('seed', [19, 23])
def test_device_actor_events_preserve_arbitrary_order_and_every_field(native, cuda, goods, friends, seed):
    engine = network_engine(seed, goods=goods, friends=friends)
    oracle = clone(engine)
    gpu = DeviceActorBasketPopulation(engine)
    for actors in ([0, 4, 2, 0], [engine.config.population-1, 6, 1]):
        events = [(a, phase) for a in actors for phase in range(5)]
        native.run_basket_agent_events(oracle, events)
        gpu.run_actor_events(events)
        actual = gpu.export_engine()
        assert not compare_states(actual, oracle)['mismatches']
        assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
        assert actual.cycle == oracle.cycle and actual.history == oracle.history
    assert gpu.stats['device_driver_host_launches'] >= 7
    assert gpu.stats['sessions'] == 14
    assert gpu.stats['session_state_upload_bytes'] == gpu.stats['session_state_download_bytes'] == 0


def test_partial_events_invalid_schedule_and_no_capture_mutation(native, cuda):
    engine = network_engine()
    oracle, gpu = clone(engine), DeviceActorBasketPopulation(engine)
    assert not compare_states(gpu.export_engine(), engine)['mismatches']
    for events in ([(0, 0), (999, 1)], [(0, 0), (1, 5)]):
        with pytest.raises(ValueError, match='in-range'):
            gpu.run_actor_events(events)
    assert not compare_states(gpu.export_engine(), engine)['mismatches']
    events = [(0, 0), (4, 1), (4, 2), (0, 3), (3, 4), (0, 1)]
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events)
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']
    assert all(getattr(gpu.export_engine(), name) == getattr(oracle, name) for name in COUNTERS)


@pytest.mark.parametrize('goods', [3, 24, 100])
@pytest.mark.parametrize('mode', ['legacy-volume', 'recent-count'])
def test_device_actor_complete_cycles_report_exactly(native, cuda, goods, mode):
    engine = network_engine(goods=goods)
    engine.config = replace(engine.config, experimental_transparency_learning_mode=mode,
        experimental_storage_class_mode='mod3', experimental_endogenous_standardization_strength=.5)
    engine.cycle = 3000
    oracle, gpu = clone(engine), DeviceActorBasketPopulation(engine)
    for _ in range(3):
        assert gpu.step() == oracle.step()
        actual = gpu.export_engine()
        assert not compare_states(actual, oracle)['mismatches']
        assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
        assert_market_scalars(actual, oracle)
        assert actual.cycle == oracle.cycle and actual.history == oracle.history


def test_invalid_scores_cannot_publish_a_device_session(native, cuda):
    gpu = DeviceActorBasketPopulation(network_engine())
    with gpu.stream:
        gpu.core[4:6].fill(np.inf)
        before = cuda.asnumpy(gpu.core)
    with pytest.raises(FloatingPointError, match='NaN score'):
        gpu.run_actor_events([(0, 1)])
    with gpu.stream:
        np.testing.assert_array_equal(cuda.asnumpy(gpu.core), before)
    with pytest.raises(RuntimeError, match='re-import'):
        gpu.export_engine()


@pytest.mark.parametrize('batch', [2, 4])
@pytest.mark.parametrize('chunk,threads', [(1, 64), (3, 128), (128, 256)])
def test_batched_wide_events_unknown_links_and_subnormal_histories(native, cuda, batch, chunk, threads):
    engine = network_engine(goods=129, friends=100)
    engine.state.friend_id[:, ::7] = -1
    tiny = np.nextafter(np.float32(0), np.float32(1))
    engine.state.friend_sold[:, ::3, ::5] = tiny
    engine.state.friend_purchased[:, ::4, ::7] = tiny
    engine.state.friend_activity[:, ::2] = tiny
    oracle = clone(engine)
    gpu = DeviceActorBasketPopulation(engine, batch_actors=batch)
    actors = [0, 4, 2, 0, engine.config.population-1, 6, 1]
    events = [(a, phase) for a in actors for phase in range(5)]
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events, attempt_chunk=chunk, threads=threads)
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
    assert gpu.stats['device_driver_host_launches'] >= (len(actors)+batch-1)//batch


def test_device_driver_transfers_only_schedule_and_compact_progress(native, cuda, monkeypatch):
    engine = network_engine()
    gpu, oracle = DeviceActorBasketPopulation(engine, batch_actors=2), clone(engine)
    events = [(a, phase) for a in [0, 4, 2, 0] for phase in range(5)]
    native.run_basket_agent_events(oracle, events)
    original_upload, original_download = cuda.asarray, cuda.asnumpy
    uploads, downloads = [], []
    def upload(value, *args, **kwargs):
        assert isinstance(value, np.ndarray) and value.dtype == np.dtype('int32')
        assert value.shape == (len(events), 2)
        uploads.append(value.nbytes)
        return original_upload(value, *args, **kwargs)
    def download(value, *args, **kwargs):
        assert value.dtype == np.dtype('int32') and value.shape == (10,)
        downloads.append(value.nbytes)
        return original_download(value, *args, **kwargs)
    with monkeypatch.context() as audit:
        audit.setattr(cuda, 'asarray', upload)
        audit.setattr(cuda, 'asnumpy', download)
        gpu.run_actor_events(events)
    assert sum(uploads) == gpu.stats['device_driver_event_upload_bytes']
    assert sum(downloads) == gpu.stats['control_download_bytes']
    assert gpu.stats['session_state_upload_bytes'] == gpu.stats['session_state_download_bytes'] == 0
    assert 0 < gpu.stats['device_driver_max_kernel_seconds'] <= gpu.stats['device_driver_max_dispatch_seconds']+.01
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


@pytest.mark.parametrize('options', [dict(batch_actors=0), dict(batch_actors=9),
    dict(batch_actors=True), dict(batch_actors=1.5), dict(defer_score_validation=False),
    dict(session_chunk_budget=0), dict(session_chunk_budget=9), dict(session_chunk_budget=True)])
def test_bad_driver_options_rejected_before_device_allocation(options, monkeypatch):
    from emergent_money.basket_gpu_population import ResidentBasketPopulation
    def forbidden(*args, **kwargs):
        raise AssertionError('Must validate driver-specific options before allocating')
    monkeypatch.setattr(ResidentBasketPopulation, '__init__', forbidden)
    with pytest.raises(ValueError):
        DeviceActorBasketPopulation(None, **options)


@pytest.mark.parametrize('budget', [1, 2, 4])
def test_yielded_session_resumes_without_rescoring_or_reordering(native, cuda, budget):
    engine = network_engine()
    oracle = clone(engine)
    gpu = DeviceActorBasketPopulation(engine, batch_actors=4, session_chunk_budget=budget)
    events = [(a, phase) for a in [0, 4, 2, 0] for phase in range(5)]
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events, attempt_chunk=1)
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
    assert gpu.stats['device_driver_yields'] > 0
    with gpu.stream:
        assert int(cuda.asnumpy(gpu.driver_continuation)[0]) == -1
