from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_rank_bins_probe import (
    HELPERS, RankBinsBasketPopulation, install_rank_bins, rank_bins_source)
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session, assert_common_pair_list


def assert_bins(gpu,cuda):
    keys = cuda.asnumpy(gpu.search.keys)
    meta,payload = cuda.asnumpy(gpu.rank_bin_meta),cuda.asnumpy(gpu.rank_bin_payload)
    invalid = np.iinfo(np.uint64).max
    for raw,row,data in zip(keys,meta,payload):
        expected = raw[raw!=invalid]
        assert row[0]==0 and row[64]==len(expected)
        assert np.all(row[1:65]>=row[:64]) and row[66]<=26
        np.testing.assert_array_equal(np.sort(data[:row[64]]),np.sort(expected))
        for b in range(64):
            high = (data[row[b]:row[b+1]]>>np.uint64(32)).astype(np.uint32)
            np.testing.assert_array_equal((high-row[65])>>row[66],np.full(high.size,b,np.uint32))
    assert_common_pair_list(gpu,cuda)


def test_source_composition_rejects_missing_or_repeated_anchor():
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    with pytest.raises(ValueError,match='anchor'):
        rank_bins_source(rank_bins_source(source))


@pytest.mark.parametrize('goods,friends',[(3,8),(17,17),(24,8),(100,30),(100,100),(129,8),(257,8)])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('chunk,threads',[(1,64),(3,128),(128,256)])
def test_all_attempts_ties_live_commits_and_every_index_key(cuda,native,goods,friends,deal,chunk,threads):
    engine = fixture_engine(goods=goods,friends=friends)
    gpu = ResidentBasketSession(capture_session(engine,0,native,deal_type=deal))
    install_rank_bins(gpu)
    compare_session(engine,native,reused=gpu,deal=deal,chunk=chunk,threads=threads)
    assert_bins(gpu,cuda)


@pytest.mark.parametrize('goods',[3,17,100,129])
@pytest.mark.parametrize('pairwise',[False,True])
def test_dense_exhaustion_refill_lowered_frontier_and_fixed_scratch_reset(cuda,native,goods,pairwise):
    engine = fixture_engine(goods=goods,friends=8,pairwise=pairwise)
    engine.state.role[:]=11
    engine.state.stock[:]=3*engine.state.base_need
    engine.state.needs_level[:]=1
    engine.state.stock_limit[:]=10*engine.state.base_need
    gpu = ResidentBasketSession(capture_session(engine,0,native,max_attempts=17))
    install_rank_bins(gpu)
    compare_session(engine,native,reused=gpu,max_attempts=17,chunk=1)
    assert_bins(gpu,cuda)
    other = fixture_engine(goods=goods,friends=8,seed=41,pairwise=pairwise)
    compare_session(other,native,reused=gpu,max_attempts=17,deal=2,chunk=3)
    assert_bins(gpu,cuda)
    other.state.friend_id[0]=-1
    compare_session(other,native,reused=gpu,max_attempts=17)
    assert_bins(gpu,cuda)
    compare_session(engine,native,reused=gpu,max_attempts=2,chunk=1)
    assert_bins(gpu,cuda)
    with pytest.raises(ValueError,match='capacity'):
        gpu.reset(capture_session(other,0,native,max_attempts=18))


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_three_complete_cycles_and_subnormal_memories(cuda,native,reserve):
    engine = fixture_engine(goods=9,friends=4,reserve=reserve)
    engine.state.friend_sold[:,::2]=np.nextafter(np.float32(0),np.float32(1))
    gpu = RankBinsBasketPopulation(engine)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
        with gpu.stream:
            assert_bins(gpu.session,cuda)


@pytest.mark.parametrize('threads',[64,128,256])
@pytest.mark.parametrize('mode',['empty','equal','wide','adjacent','subnormal'])
def test_synthetic_integer_extremes_empty_bins_and_frontier_ties(cuda,threads,mode):
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    source=source.split('__device__ void refresh_common_pairs(',1)[0]+HELPERS+'''
extern "C" __global__ void bin_probe(const Key* raw,Key* payload,unsigned int* meta,
    const unsigned char* own,const unsigned char* supply,const unsigned char* accept,
    const unsigned char* forbidden,Key* result,int cells,int G,int need,Key frontier) {
    __shared__ Key scratch[256];
    build_rank_bins(raw,payload,meta,cells,scratch);
    const Key best=rank_bin_minimum(payload,meta,own,supply,accept,forbidden,G,need,frontier,scratch);
    if(threadIdx.x==0) result[0]=best;
}
'''
    kernel=cuda.RawKernel(source,'bin_probe',options=('--std=c++17',),enable_cooperative_groups=True)
    rng=np.random.default_rng(9)
    G,F,need=17,13,3
    cells=G*F
    high=rng.integers(0,2**32-1,cells,dtype=np.uint64)
    if mode=='equal': high[:]=0xfffffffe
    if mode=='adjacent': high=rng.integers(127,131,cells,dtype=np.uint64)
    if mode=='subnormal': high=rng.choice(np.array([0xff800000,0xfffffffd,0xfffffffe],np.uint64),cells)
    keys=(high<<np.uint64(32))|np.arange(cells,dtype=np.uint64)
    keys[::7]=np.iinfo(np.uint64).max
    if mode=='empty': keys[:]=np.iinfo(np.uint64).max
    own=rng.integers(0,2,G,dtype=np.uint8)
    supply=rng.integers(0,2,(F,G),dtype=np.uint8)
    accept=rng.integers(0,2,cells,dtype=np.uint8)
    forbidden=rng.integers(0,2,(G,G),dtype=np.uint8)
    own_gpu,supply_gpu,accept_gpu,forbidden_gpu=map(cuda.asarray,(own,supply,accept,forbidden))
    raw=cuda.asarray(keys);payload=cuda.empty(cells,cuda.uint64);meta=cuda.empty(68,cuda.uint32)
    result=cuda.empty(1,cuda.uint64)
    live=own[np.arange(cells)%G].astype(bool)&supply[:,need].repeat(G).astype(bool)&accept.astype(bool)&~forbidden[need,np.arange(cells)%G].astype(bool)
    for frontier in [0,*sorted(map(int,keys[::31])),2**64-1]:
        kernel((1,),(threads,),(raw,payload,meta,own_gpu,supply_gpu,accept_gpu,forbidden_gpu,
            result,np.int32(cells),np.int32(G),np.int32(need),np.uint64(frontier)))
        eligible=keys[live&(keys>=frontier)&(keys!=np.iinfo(np.uint64).max)]
        expected=min(eligible) if eligible.size else np.iinfo(np.uint64).max
        assert cuda.asnumpy(result)[0]==expected
        row,data=cuda.asnumpy(meta),cuda.asnumpy(payload)
        np.testing.assert_array_equal(np.sort(data[:row[64]]),np.sort(keys[keys!=np.iinfo(np.uint64).max]))


@pytest.mark.parametrize('rank,warp',[('sorted',False),('unsorted',True)])
def test_unsupported_layouts_fail_before_install(cuda,native,rank,warp):
    gpu=ResidentBasketSession(capture_session(fixture_engine(),0,native),rank_mode=rank,warp_rows=warp)
    with pytest.raises(ValueError,match='block rows'):
        install_rank_bins(gpu)


def test_exhaustive_nan_guard_precedes_index_publication(cuda,native,monkeypatch):
    gpu=RankBinsBasketPopulation(fixture_engine())
    with gpu.stream:
        before=cuda.asnumpy(gpu.core).copy()
    rebuild=gpu.session.search._rebuild_scores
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
