from __future__ import annotations

import copy

import numpy as np
import pytest

from emergent_money.basket_gpu_lazy_scores import (LazyBasketPopulation,
    LazyResidentBasketSession, lazy_score_sources)
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from emergent_money.agent_wave_probe import compare_states, COUNTERS
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session


def test_source_assembly_reuses_canonical_arithmetic_and_dependency_gates():
    for goods,friends in [(3,1),(24,8),(100,100),(129,12)]:
        session,score=lazy_score_sources(goods,friends)
        assert f'const int G={goods}, F={friends};' in session
        assert session.count('basket_lazy_key(keys,quotes,need,local,G,F)')==2
        assert 'raw_keys[i]!=INVALID_KEY && raw_keys[i]!=~0ULL-1' in session
        assert 'basket_lazy_dependency(raw_keys,quotes,deps,offer,g,G,s.F)' in session
        assert 'basket_lazy_dependency(raw_keys,quotes,deps,need,g,G,s.F)' in session
        assert 'atomicExch(invalid, 1u)' in score


@pytest.mark.parametrize('seed',[19,23,41,2009,2011])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('precompute',[False,True])
def test_lazy_every_attempt_and_commit_matches_native(native,cuda,seed,deal,precompute):
    capture=capture_session(fixture_engine(seed),0,native,deal_type=deal)
    gpu=LazyResidentBasketSession(capture,precompute_eligible=precompute)
    compare_session(fixture_engine(seed),native,deal=deal,reused=gpu)
    assert int(cuda.asnumpy(gpu.unsafe)[0])==0


@pytest.mark.parametrize('goods,friends,threads,warp',[
    (3,8,64,False),(24,8,128,True),(100,100,256,False),(129,8,64,False)])
@pytest.mark.parametrize('pairwise',[False,True])
@pytest.mark.parametrize('precompute',[False,True])
def test_lazy_replenishment_chunk_boundaries_and_wide_rows(native,cuda,goods,friends,threads,warp,pairwise,precompute):
    engine=fixture_engine(goods=goods,friends=friends,pairwise=pairwise)
    capture=capture_session(engine,0,native,max_attempts=71)
    gpu=LazyResidentBasketSession(capture,warp_rows=warp,precompute_eligible=precompute)
    compare_session(engine,native,reused=gpu,chunk=1,threads=threads,max_attempts=71)


@pytest.mark.parametrize('value',[0.,np.nextafter(np.float32(0),np.float32(1)),
    1e-6,1.,1e20])
@pytest.mark.parametrize('positive',[False,True])
@pytest.mark.parametrize('precompute',[False,True])
def test_finite_proof_bound_keys_equal_original(cuda,native,value,positive,precompute):
    capture=capture_session(fixture_engine(goods=5,friends=4),0,native)
    packed=capture['workspace']['packed'].copy().reshape(-1)
    goods,friends=5,4
    fields=packed.reshape(3+5*friends,goods)
    fields[:2]=value
    fields[2]=12
    if positive:
        fields[:2]=0
    for f in range(friends):
        fields[3+5*f:5+5*f]=value
        if positive:
            fields[4+5*f]=0
        fields[5+5*f]=12
        fields[6+5*f]=1
        fields[7+5*f]=0
    capture['workspace']['packed']=packed
    local=capture['arrays']['local']
    gpu=LazyResidentBasketSession(capture,precompute_eligible=precompute)
    assert int(cuda.asnumpy(gpu.unsafe)[0])==0
    code,_=lazy_score_sources(goods,friends)
    code+='''
extern "C" __global__ void materialize(unsigned long long* keys,const float* packed,int G,int F) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<G*G*F) basket_lazy_key(keys,packed,i/(G*F),i%(G*F),G,F);
}
'''
    kernel=cuda.RawKernel(code,'materialize',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
        enable_cooperative_groups=True)
    quotes=gpu.device['local'][local.size:]
    kernel((1,),(128,),(gpu.keys,quotes,np.int32(goods),np.int32(friends)))
    reference=ResidentBasketSession(capture)
    np.testing.assert_array_equal(cuda.asnumpy(gpu.keys),cuda.asnumpy(reference.keys))


@pytest.mark.parametrize('field,value',[(0,2e20),(0,-1.),(2,3.),(6,1.1),(7,-.1)])
def test_outside_proof_range_falls_back_to_full_original_scoring(cuda,native,field,value):
    capture=capture_session(fixture_engine(goods=5,friends=4),0,native)
    packed=capture['workspace']['packed'].copy().reshape(23,5)
    packed[field,0]=value
    capture['workspace']['packed']=packed.reshape(-1)
    gpu=LazyResidentBasketSession(capture)
    reference=ResidentBasketSession(capture)
    assert int(cuda.asnumpy(gpu.unsafe)[0])==1
    np.testing.assert_array_equal(cuda.asnumpy(gpu.keys),cuda.asnumpy(reference.keys))


def test_unsafe_nan_score_fails_before_mutating_session(cuda,native):
    capture=capture_session(fixture_engine(goods=5,friends=4),0,native)
    gpu=LazyResidentBasketSession(capture)
    quotes=gpu.device['local'][capture['arrays']['local'].size:]
    packed=capture['workspace']['packed'].copy().reshape(23,5)
    # Two finite overflowing quotients produce inf-inf even for unused cells.
    packed[0]=0
    packed[1]=np.finfo(np.float32).max
    packed[3]=np.finfo(np.float32).max
    packed[4]=0
    packed[5]=11
    packed[6:8]=1
    quotes.set(packed.reshape(-1))
    before=cuda.asnumpy(gpu.device['local']).copy()
    gpu._prepare_scores(quotes,validate_on_host=False)
    gpu.search.initialize_score_control(gpu.scratch['control'])
    with pytest.raises(FloatingPointError,match='NaN score'):
        gpu.execute()
    np.testing.assert_array_equal(cuda.asnumpy(gpu.device['local']),before)


def test_sorted_mode_rejected_before_gpu_work():
    with pytest.raises(ValueError,match='unsorted'):
        LazyResidentBasketSession({},rank_mode='sorted')


@pytest.mark.parametrize('precompute',[False,True])
def test_complete_small_three_cycles_equal_rust(native,cuda,precompute):
    engine=fixture_engine(goods=8,friends=4)
    gpu=LazyBasketPopulation(engine,precompute_eligible=precompute)
    for _ in range(3):
        actual_snapshot=gpu.step()
        expected_snapshot=engine.step()
        actual=gpu.export_engine()
        assert not compare_states(engine,actual)['mismatches']
        assert actual_snapshot==expected_snapshot
        assert actual.history==engine.history and actual.cycle==engine.cycle
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
