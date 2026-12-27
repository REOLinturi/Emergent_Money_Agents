from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_predicate_bitset_probe import (
    PredicateBitsetBasketPopulation, install_predicate_bitsets, predicate_bitset_source)
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session, assert_common_pair_list


def assert_bitsets(gpu,cuda):
    keys = cuda.asnumpy(gpu.search.keys)
    actual = cuda.asnumpy(gpu.candidate_bits)
    own = cuda.asnumpy(gpu.scratch['own']).astype(bool)
    accept = cuda.asnumpy(gpu.scratch['accept']).reshape(-1).astype(bool)
    cells = gpu.goods*gpu.friends
    expected = np.zeros_like(actual)
    for row in range(gpu.goods+1):
        active = (keys[row]!=np.iinfo(np.uint64).max if row<gpu.goods else
            accept & own[np.arange(cells)%gpu.goods])
        for local in np.flatnonzero(active):
            expected[row,local//32] |= np.uint32(1)<<np.uint32(local%32)
    np.testing.assert_array_equal(actual,expected)
    assert_common_pair_list(gpu,cuda)


def test_changed_or_repeated_composition_fails():
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    with pytest.raises(ValueError,match='anchor'):
        predicate_bitset_source(predicate_bitset_source(source))


@pytest.mark.parametrize('goods,friends',[(3,8),(17,8),(24,8),(100,30),(100,100),(129,8),(257,8)])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('chunk,threads',[(1,64),(3,128),(128,256)])
def test_exact_all_attempts_commits_and_every_frozen_live_bit(cuda,native,goods,friends,deal,chunk,threads):
    engine = fixture_engine(goods=goods,friends=friends)
    gpu = ResidentBasketSession(capture_session(engine,0,native,deal_type=deal))
    install_predicate_bitsets(gpu)
    compare_session(engine,native,reused=gpu,deal=deal,chunk=chunk,threads=threads)
    assert_bitsets(gpu,cuda)


@pytest.mark.parametrize('pairwise',[False,True])
@pytest.mark.parametrize('goods',[3,17,100,129])
def test_dense_ties_partial_words_replenishment_and_reset(cuda,native,pairwise,goods):
    engine = fixture_engine(goods=goods,friends=8,pairwise=pairwise)
    engine.state.role[:] = 11
    engine.state.stock[:] = 3*engine.state.base_need
    engine.state.needs_level[:] = 1
    engine.state.stock_limit[:] = 10*engine.state.base_need
    engine.state.purchase_price[:] = 3
    engine.state.sales_price[:] = 1
    gpu = ResidentBasketSession(capture_session(engine,0,native,max_attempts=17))
    install_predicate_bitsets(gpu)
    for deal in (1,2):
        compare_session(engine,native,reused=gpu,max_attempts=17,chunk=1,deal=deal)
        assert_bitsets(gpu,cuda)
    other = fixture_engine(seed=41,goods=goods,friends=8,pairwise=pairwise)
    compare_session(other,native,reused=gpu,max_attempts=17,chunk=3)
    assert_bitsets(gpu,cuda)
    other.state.friend_id[0] = -1
    compare_session(other,native,reused=gpu,max_attempts=17)
    assert_bitsets(gpu,cuda)
    with pytest.raises(ValueError,match='capacity'):
        gpu.reset(capture_session(other,0,native,max_attempts=18))
    compare_session(engine,native,reused=gpu,max_attempts=2,chunk=1)
    assert_bitsets(gpu,cuda)


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_three_full_cycles_and_subnormal_memories_remain_exact(cuda,native,reserve):
    engine = fixture_engine(goods=9,friends=4,reserve=reserve)
    engine.state.friend_sold[:,::2] = np.nextafter(np.float32(0),np.float32(1))
    gpu = PredicateBitsetBasketPopulation(engine)
    for _ in range(3):
        a,b = gpu.step(),engine.step()
        actual = gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
        with gpu.stream:
            assert_bitsets(gpu.session,cuda)


@pytest.mark.parametrize('rank,warp',[('sorted',False),('unsorted',True)])
def test_unsupported_layouts_fail_before_install(cuda,native,rank,warp):
    gpu = ResidentBasketSession(capture_session(fixture_engine(),0,native),rank_mode=rank,warp_rows=warp)
    with pytest.raises(ValueError,match='block rows'):
        install_predicate_bitsets(gpu)


def test_nan_score_guard_still_precedes_any_binding_work(cuda,native,monkeypatch):
    gpu = PredicateBitsetBasketPopulation(fixture_engine())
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
