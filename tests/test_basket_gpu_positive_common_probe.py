from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_positive_common_probe import (
    PositiveCommonBasketPopulation, install_positive_common, positive_common_source)
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session, assert_common_pair_list


def assert_positive_lists(gpu, cuda):
    own = cuda.asnumpy(gpu.scratch['own']).astype(bool)
    accept = cuda.asnumpy(gpu.scratch['accept']).reshape(-1).astype(bool)
    keys = cuda.asnumpy(gpu.search.keys)
    lists = cuda.asnumpy(gpu.positive_common)
    cells = gpu.goods*gpu.friends
    common = accept & own[np.arange(cells) % gpu.goods]
    for need, row in enumerate(lists):
        expected = np.flatnonzero(common & (keys[need] != np.iinfo(np.uint64).max))
        assert row[0] == expected.size
        np.testing.assert_array_equal(np.sort(row[1:1+row[0]]), expected)
        back = np.full(cells, np.iinfo(np.uint32).max, np.uint32)
        for index, local in enumerate(row[1:1+row[0]]):
            back[local] = index
        np.testing.assert_array_equal(row[1+cells:], back)
    assert_common_pair_list(gpu, cuda)


def test_composition_refuses_changed_or_repeated_source():
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    with pytest.raises(ValueError, match='anchor'):
        positive_common_source(positive_common_source(source))


@pytest.mark.parametrize('goods,friends', [(3,8), (24,8), (100,30), (100,100), (129,8), (257,8)])
@pytest.mark.parametrize('deal', [1,2])
@pytest.mark.parametrize('chunk,threads', [(1,64), (3,128), (128,256)])
def test_all_attempts_commits_and_live_inverse_lists_are_exact(cuda,native,goods,friends,deal,chunk,threads):
    engine = fixture_engine(goods=goods, friends=friends)
    gpu = ResidentBasketSession(capture_session(engine,0,native,deal_type=deal))
    install_positive_common(gpu)
    compare_session(engine,native,reused=gpu,deal=deal,chunk=chunk,threads=threads)
    assert_positive_lists(gpu,cuda)


@pytest.mark.parametrize('goods', [3,17,100,129])
@pytest.mark.parametrize('pairwise', [False,True])
def test_dense_lists_exhaustion_replenishment_and_reset(cuda,native,goods,pairwise):
    engine = fixture_engine(goods=goods,friends=8,pairwise=pairwise)
    engine.state.role[:] = 11
    engine.state.stock[:] = 3*engine.state.base_need
    engine.state.needs_level[:] = 1
    engine.state.stock_limit[:] = 10*engine.state.base_need
    gpu = ResidentBasketSession(capture_session(engine,0,native,max_attempts=17))
    install_positive_common(gpu)
    compare_session(engine,native,reused=gpu,max_attempts=17,chunk=1)
    assert_positive_lists(gpu,cuda)
    other = fixture_engine(goods=goods,friends=8,seed=41,pairwise=pairwise)
    compare_session(other,native,reused=gpu,max_attempts=17,deal=2,chunk=3)
    assert_positive_lists(gpu,cuda)
    other.state.friend_id[0] = -1
    compare_session(other,native,reused=gpu,max_attempts=17)
    assert_positive_lists(gpu,cuda)
    compare_session(engine,native,reused=gpu,max_attempts=2,chunk=1)
    assert_positive_lists(gpu,cuda)
    with pytest.raises(ValueError,match='capacity'):
        gpu.reset(capture_session(other,0,native,max_attempts=18))


@pytest.mark.parametrize('reserve', [0.,.5,2.])
def test_three_complete_cycles_and_subnormal_memories_are_exact(cuda,native,reserve):
    engine = fixture_engine(goods=9,friends=4,reserve=reserve)
    engine.state.friend_sold[:,::2] = np.nextafter(np.float32(0),np.float32(1))
    gpu = PositiveCommonBasketPopulation(engine)
    for _ in range(3):
        a,b = gpu.step(),engine.step()
        actual = gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
        with gpu.stream:
            assert_positive_lists(gpu.session,cuda)


@pytest.mark.parametrize('rank,warp', [('sorted',False),('unsorted',True)])
def test_unsupported_layouts_fail_before_install(cuda,native,rank,warp):
    gpu = ResidentBasketSession(capture_session(fixture_engine(),0,native),rank_mode=rank,warp_rows=warp)
    with pytest.raises(ValueError,match='block rows'):
        install_positive_common(gpu)


def test_exhaustive_nan_guard_precedes_positive_list_publication(cuda,native,monkeypatch):
    gpu = PositiveCommonBasketPopulation(fixture_engine())
    with gpu.stream:
        before = cuda.asnumpy(gpu.core).copy()
    rebuild = gpu.session.search._rebuild_scores
    def corrupt(device,**kwargs):
        rebuild(device,**kwargs)
        gpu.session.search._invalid.fill(1)
    monkeypatch.setattr(gpu.session.search,'_rebuild_scores',corrupt)
    with pytest.raises(FloatingPointError,match='NaN score'):
        gpu.run_sessions([0])
    with gpu.stream:
        np.testing.assert_array_equal(cuda.asnumpy(gpu.core),before)
    with pytest.raises(RuntimeError,match='re-import'):
        gpu.export_engine()
