import hashlib
from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_publication_probe import (LITMUS_SOURCE,
    PublicationEpochSession, PublicationEpochBasketPopulation, publication_epoch_source)
from emergent_money.basket_gpu_session import capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session, assert_common_pair_list


@pytest.mark.parametrize('blocks', [1, 2, 17, 76])
@pytest.mark.parametrize('threads', [64, 128, 256])
def test_release_acquire_every_writer_reader_continuation_reset(cuda, blocks, threads):
    props = cuda.cuda.runtime.getDeviceProperties(cuda.cuda.runtime.getDevice())
    assert props['major'] >= 7
    kernel = cuda.RawKernel(LITMUS_SOURCE, 'publication_litmus',
        options=('--std=c++17',), enable_cooperative_groups=True)
    kernel.compile()
    limit = cuda.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
        kernel.kernel.ptr, threads, 0)*props['multiProcessorCount']
    assert blocks <= limit
    epoch, failures = cuda.zeros(1, cuda.uint32), cuda.zeros(1, cuda.uint32)
    payload = cuda.arange(threads, dtype=cuda.uint32)
    for iterations in (1, 32, 257, 1):
        kernel((blocks,), (threads,), (epoch, payload, failures, np.uint32(iterations)))
        assert int(cuda.asnumpy(failures)[0]) == 0
    assert int(cuda.asnumpy(epoch)[0]) == 291
    epoch.fill(0)
    payload.set(np.arange(threads, dtype=np.uint32))
    kernel((blocks,), (threads,), (epoch, payload, failures, np.uint32(3)))
    assert int(cuda.asnumpy(failures)[0]) == 0
    assert int(cuda.asnumpy(epoch)[0]) == 3


def test_only_final_grid_arrival_changed_and_full_trace_preserved():
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    code = publication_epoch_source(source)
    assert code.count('session_barrier(grid);') == source.count('session_barrier(grid);')-1
    assert code.count('event[') == source.count('event[') == 10
    assert 'ld.acquire.gpu.u32' in code and 'st.release.gpu.u32' in code
    assert 'while(publication_load(epoch)!=expected)' in code
    assert hashlib.sha256(LITMUS_SOURCE.encode()).hexdigest()
    with pytest.raises(ValueError, match='publication anchor'):
        publication_epoch_source(code)


@pytest.mark.parametrize('goods,friends', [(3,8), (17,17), (24,8), (100,30), (100,100), (129,8), (257,8)])
@pytest.mark.parametrize('deal', [1,2])
@pytest.mark.parametrize('chunk,threads', [(1,64), (3,128), (128,256)])
def test_every_attempt_and_all_native_fields_unchanged(cuda, native, goods, friends, deal, chunk, threads):
    engine = fixture_engine(goods=goods, friends=friends)
    normal, _ = compare_session(engine, native, deal=deal, chunk=chunk, threads=threads)
    gpu = PublicationEpochSession(capture_session(engine, 0, native, deal_type=deal))
    gpu.publication_epoch.fill(0xffffffff)
    result = gpu.run(attempt_chunk=chunk, threads=threads)
    for name, expected in normal.device.items():
        np.testing.assert_array_equal(cuda.asnumpy(gpu.device[name]), cuda.asnumpy(expected), err_msg=name)
    for name, expected in normal.scratch.items():
        if name != 'trace':
            np.testing.assert_array_equal(cuda.asnumpy(gpu.scratch[name]), cuda.asnumpy(expected), err_msg=name)
    count = int(result['control'][0])
    np.testing.assert_array_equal(result['trace'], cuda.asnumpy(normal.scratch['trace'])[:count])
    assert int(cuda.asnumpy(gpu.publication_epoch)[0]) in (count, count+1)
    assert_common_pair_list(gpu, cuda)


@pytest.mark.parametrize('reserve', [0., .5, 2.])
def test_three_whole_cycles_reciprocal_links_subnormals_and_reports(cuda, native, reserve):
    engine = fixture_engine(goods=9, friends=4, reserve=reserve)
    engine.state.friend_sold[:,::2] = np.nextafter(np.float32(0), np.float32(1))
    gpu = PublicationEpochBasketPopulation(engine)
    for _ in range(3):
        a, b = gpu.step(), engine.step()
        actual = gpu.export_engine()
        assert not compare_states(actual, engine)['mismatches']
        assert a == b and actual.cycle == engine.cycle and actual.history == engine.history
        assert all(getattr(actual, name) == getattr(engine, name) for name in COUNTERS)


def test_fixed_tail_smaller_limit_empty_sessions_and_nan_failure(cuda, native, monkeypatch):
    engine = fixture_engine()
    gpu = PublicationEpochSession(capture_session(engine, 0, native, max_attempts=17), blocks=1)
    gpu.run(attempt_chunk=1)
    gpu.reset(capture_session(engine, 0, native, max_attempts=2))
    result = gpu.run(attempt_chunk=1)
    normal, _ = compare_session(engine, native, max_attempts=2, chunk=1)
    np.testing.assert_array_equal(result['trace'], cuda.asnumpy(normal.scratch['trace'])[:result['control'][0]])
    assert gpu.publication_epoch.data.ptr == gpu.scratch['trace'].data.ptr+17*80
    with pytest.raises(ValueError, match='capacity'):
        gpu.reset(capture_session(engine, 0, native, max_attempts=18))
    engine.state.stock.fill(0)
    gpu.reset(capture_session(engine, 0, native, max_attempts=2))
    result = gpu.run(attempt_chunk=1)
    assert result['control'][0] == 0 and int(cuda.asnumpy(gpu.publication_epoch)[0]) == 1
    owner = PublicationEpochBasketPopulation(engine)
    with owner.stream:
        before = cuda.asnumpy(owner.core).copy()
    rebuild = owner.session.search._rebuild_scores
    def corrupt(device, **kwargs):
        rebuild(device, **kwargs)
        owner.session.search._invalid.fill(1)
    monkeypatch.setattr(owner.session.search, '_rebuild_scores', corrupt)
    with pytest.raises(FloatingPointError, match='NaN score'):
        owner.run_sessions([0])
    with owner.stream:
        np.testing.assert_array_equal(cuda.asnumpy(owner.core), before)
    with pytest.raises(RuntimeError, match='re-import'):
        owner.export_engine()
