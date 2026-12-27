"""Proof and boundary gates for omission, not a truncated economic choice set."""
from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_frontier_certificate_probe import (
    FRONTIER_HELPER,FrontierCertificateSession,FrontierCertificateAuditPopulation,frontier_certificate_source)
from emergent_money.basket_gpu_observation_sum_probe import observation_sum_source
from test_basket_gpu_session import cuda,native
import test_basket_gpu_session as gates
from test_basket_gpu_population import network_engine,clone
from test_basket_gpu_actor_graph_probe import turns
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.agent_wave_probe import COUNTERS,compare_states


def test_transform_preserves_all_nonsearch_decisions_and_fails_closed():
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code=frontier_certificate_source(normal)
    combined=observation_sum_source(normal,'combined')
    start='        session_barrier(grid);\n        // The winner'
    assert code[code.index(start):]==combined[combined.index(start):]
    assert code.count('session_barrier(grid);')==combined.count('session_barrier(grid);')
    assert code[:code.index('__device__ Key row_minimum(')].replace(FRONTIER_HELPER+'\n','')==combined[:combined.index('__device__ Key row_minimum(')]
    assert 'best[need]=chosen;if(max_need>0.) frontiers[need]=chosen;dirty[need]=0;' in code
    with pytest.raises(ValueError,match='source anchor'):
        frontier_certificate_source(normal.replace('            Key chosen=INVALID_KEY;','            Key chosen=0;'))
    with pytest.raises(ValueError,match='allocated attempt capacity'):
        frontier_certificate_source(normal,audit=True)
    audited=frontier_certificate_source(normal,audit=True,attempt_capacity=1000)
    assert audited.count('trace+(long long)1000*10')==2


@pytest.mark.parametrize('threads',[64,128,256])
def test_actual_cuda_certificate_matches_exhaustive_integer_search(cuda,threads):
    goods,friends,cases=9,7,1024
    cells=goods*friends
    rng=np.random.default_rng(2009)
    invalid=np.uint64(2**64-1)
    keys=np.full((cases,goods,cells),invalid,np.uint64)
    need=rng.integers(0,goods,cases,dtype=np.int32)
    own=(rng.random((cases,goods))>.2).astype(np.uint8)
    supply=(rng.random((cases,cells))>.2).astype(np.uint8)
    accept=(rng.random((cases,cells))>.2).astype(np.uint8)
    forbidden=(rng.random((cases,goods*goods))<.2).astype(np.uint8)
    frontier=np.zeros(cases,np.uint64)
    expected=np.full(cases,invalid,np.uint64)
    hits=np.zeros(cases,np.uint8)
    for c in range(cases):
        row=(rng.integers(1,5,cells,dtype=np.uint64)<<np.uint64(32))|np.arange(cells,dtype=np.uint64)
        row[rng.random(cells)<.1]=invalid
        keys[c,need[c]]=row
        slot=int(rng.integers(cells))
        frontier[c]=row[slot]
        if c%8==0:frontier[c]=0
        elif c%8==1:frontier[c]=invalid
        elif c%8==2:frontier[c]=np.uint64(2**32+cells+1)
        elif c%8==3:frontier[c]=np.uint64(17*2**32+slot)
        elif c%8==4:
            own[c,slot%goods]=supply[c,slot//goods*goods+need[c]]=accept[c,slot]=1
            forbidden[c,need[c]*goods+slot%goods]=0
        elif c%8==5:own[c,slot%goods]=0
        elif c%8==6:supply[c,slot//goods*goods+need[c]]=0
        else:forbidden[c,need[c]*goods+slot%goods]=1
        for local in range(cells):
            f,offer=divmod(local,goods)
            key=row[local]
            if key!=invalid and key>=frontier[c] and own[c,offer] and supply[c,f*goods+need[c]] and accept[c,local] and not forbidden[c,need[c]*goods+offer]:
                expected[c]=min(expected[c],key)
        hits[c]=frontier[c] not in (0,invalid) and expected[c]==frontier[c]
    code='#include <cuda_runtime.h>\ntypedef unsigned long long Key;\nconst Key INVALID_KEY=~0ULL;\n'+FRONTIER_HELPER+r'''
extern "C" __global__ void probe(const Key* keys,const Key* frontier,const int* need,
    const unsigned char* own,const unsigned char* supply,const unsigned char* accept,
    const unsigned char* forbidden,Key* out,unsigned char* hit,int G,int F,int C) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=C)return;
    int cells=G*F,n=need[c];const Key* rows=keys+(long long)c*G*cells;
    own+=c*G;supply+=c*cells;accept+=c*cells;forbidden+=c*G*G;
    Key chosen=certified_frontier(frontier[c],n,rows,own,supply,accept,forbidden,G,F);
    hit[c]=chosen!=INVALID_KEY;
    if(chosen==INVALID_KEY) for(int local=0;local<cells;++local) {
        int f=local/G,g=local%G;Key key=rows[n*cells+local];
        if(key!=INVALID_KEY && key>=frontier[c] && own[g] && supply[f*G+n] &&
            accept[local] && !forbidden[n*G+g]) chosen=min(chosen,key);
    }
    out[c]=chosen;
}'''
    kernel=cuda.RawKernel(code,'probe',options=('--std=c++17',))
    out,hit=cuda.empty(cases,cuda.uint64),cuda.empty(cases,cuda.uint8)
    arrays=[cuda.asarray(a) for a in (keys,frontier,need,own,supply,accept,forbidden)]
    kernel(((cases+threads-1)//threads,),(threads,),(*arrays,out,hit,np.int32(goods),np.int32(friends),np.int32(cases)))
    np.testing.assert_array_equal(cuda.asnumpy(out),expected)
    np.testing.assert_array_equal(cuda.asnumpy(hit),hits)
    assert hits.sum()>50 and (hits==0).sum()>500


@pytest.mark.parametrize('threads',[64,128,256])
@pytest.mark.parametrize('rank',['unsorted','sorted'])
def test_ties_keep_first_need_and_slot(cuda,native,monkeypatch,threads,rank):
    monkeypatch.setattr(gates,'ResidentBasketSession',FrontierCertificateSession)
    gates.test_global_equal_score_winner_is_first_need_across_warps(native,cuda,threads,rank)


@pytest.mark.parametrize('goods',[24,129])
@pytest.mark.parametrize('pairwise',[False,True])
@pytest.mark.parametrize('attempts',[1,2])
def test_exhaustion_refill_and_reset(cuda,native,monkeypatch,goods,pairwise,attempts):
    monkeypatch.setattr(gates,'ResidentBasketSession',FrontierCertificateSession)
    gates.test_post_commit_cache_crossings_and_first_trade_reset(native,cuda,goods,pairwise,attempts)


def test_audit_survives_lower_attempt_budget_without_trace_aliasing(cuda,native):
    source=network_engine(goods=24,friends=30)
    owner=FrontierCertificateAuditPopulation(clone(source),actor_batch=4)
    normal=ResidentBasketPopulation(clone(source))
    owner.max_attempts=normal.max_attempts=2
    # The ungraphed session reads capture, whereas the graph binds owner limits.
    normal.session.capture['max_attempts']=2
    assert owner.session._attempt_capacity>owner.max_attempts
    events=turns(range(4))
    owner.run_actor_events(events);normal.run_actor_events(events)
    actual,expected=owner.export_engine(),normal.export_engine()
    assert not compare_states(actual,expected)['mismatches']
    assert all(getattr(actual,n)==getattr(expected,n) for n in COUNTERS)
    assert actual._proposed_trade_count<=len(events)//5*2*2
    with owner.stream:counts=cuda.asnumpy(owner.frontier_counts).tolist()
    assert counts[2]<=counts[1]<=counts[0] and counts[4]<=counts[3]
    assert counts[0]>0
    owner.close_graphs()
