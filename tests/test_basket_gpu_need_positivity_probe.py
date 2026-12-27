from pathlib import Path
from functools import partial

import numpy as np
import pytest

from emergent_money.basket_gpu_need_positivity_probe import (NeedPositivityBasketPopulation,
    NeedPositivityAuditPopulation, POSITIVITY_METHOD, need_positivity_source)
from test_basket_gpu_session import cuda, native
from test_basket_gpu_actor_graph_probe import (
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace as trace_gate)
from test_basket_gpu_observation_sum_probe import (
    test_turns_in_native_order_with_missing_contacts_wide_ranges_and_refill as turn_gate,
    test_three_cycles_reports_tiny_observations_and_empty_initial_contacts as cycle_gate,
    test_nan_score_stops_before_publication_next_stage_or_actor as failure_gate,
    test_completed_checkpoint_resumes_on_rust_and_reimports_into_candidate as resume_gate,
    test_warp_rows_uses_original_ordered_observation_without_extra_warming as warp_gate)


def test_only_row_predicate_is_omitted_not_selected_demand():
    normal = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code = need_positivity_source(normal)
    assert 'double maximum=s.maximum_need(need,deal);' in code
    assert code.count('max_need=positive?1.:s.maximum_need(need,deal)') == 1
    assert 'target_valid[good]) return false' in code
    assert 'target_valid[good]=1' not in POSITIVITY_METHOD
    with pytest.raises(ValueError):
        need_positivity_source(normal.replace('max_need=s.maximum_need(need,deal); start=0;', ''))
    with pytest.raises(ValueError):
        need_positivity_source(normal, audit=True, attempt_capacity=True)


@pytest.mark.parametrize('friends', [4,30,100])
def test_certificate_implies_actual_positive_for_real_device_arithmetic(cuda, friends):
    cases,goods = 512,3
    rng = np.random.default_rng(2009+friends)
    local = rng.uniform(0.,100.,(cases,17,friends+1,goods)).astype(np.float32)
    roles = np.full((cases,friends+1,goods),11,np.int32)
    levels = rng.uniform(1.,10.,(cases,friends+1)).astype(np.float32)
    elastic = rng.uniform(0.,5.,(cases,goods)).astype(np.float32)
    ids = np.ones((cases,friends),np.int32); ids[:,::3]=-1
    sold = np.ldexp(rng.uniform(0.,2.,(cases,friends,goods)),
        rng.integers(-140,80,(cases,friends,goods))).astype(np.float32)
    transparency = rng.uniform(.01,1.,sold.shape).astype(np.float32)
    params = np.zeros((cases,8),np.float64)
    params[:,[0,2,3]] = rng.uniform(0.,10.,(cases,3))
    params[:,1]=1.;params[:,4]=.01;params[:,5]=2.
    # Ensure both the legacy and aspiration backstops and unsafe fallback inputs.
    local[:20,0,0]=0.;local[:20,3,0]=1000.;local[:10,7,0]=1000.
    local[:10,6,0]=0.;local[10:20,7,0]=0.;local[10:20,6,0]=10000.
    params[10:20,2]=2.
    local[20,0,0]=np.nan;local[21,3,0]=np.inf;local[22,3,0]=-1.
    local[23,1,0]=-1.;local[24,0,0]=-1.
    sold[25]=np.nan;transparency[26]=np.inf;params[27,0]=np.inf
    params[28,3]=np.nan;params[29,2]=np.inf
    # Exact base-current boundary, its neighboring f32 stocks, and huge/small
    # scales where the f64 subtraction rounds. No reserve extension hides it.
    for c in range(30,40):
        levels[c]=1.;local[c,2,0]=1.;local[c,3,0]=50.
        local[c,6,0]=0.;local[c,7,0]=100.;params[c,[0,2,3]]=0.
        local[c,0,0]=np.nextafter(np.float32(49.),
            np.float32(0. if c%2==0 else 100.)) if c%3 else np.float32(49.)
    for c in range(40,50):
        levels[c]=1.;local[c,2,0]=np.float32(1.e-20);local[c,3,0]=np.float32(1.e38)
        local[c,6,0]=0.;local[c,7,0]=100.;params[c,[0,2,3]]=0.
        local[c,0,0]=np.nextafter(np.float32(1.e38),np.float32(0.)) if c%2 else np.float32(1.e38)
    normal = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code = need_positivity_source(normal) + r'''
extern "C" __global__ void prove(float *values,const int *roles,const float *levels,
        const float *elastic,const int *ids,float *sold,const float *tce,const double *params,
        double *targets,unsigned char *valid,unsigned char *budget,double *observations,
        unsigned char *observed,double *result,int G,int F) {
    if(threadIdx.x) return;
    const int c=blockIdx.x;
    Local s={values+(long long)c*FIELD_COUNT*(F+1)*G,roles+c*(F+1)*G,levels+c*(F+1),
        elastic+c*G,ids+c*F,sold+c*F*G,tce+c*F*G,params+c*8,targets+c*G,valid+c*G,
        budget+c*G,observations+c*G*4,observed+c*G,G,F,15};
    for(int g=0;g<G;++g) {
        result[(c*G+g)*3]=s.certified_base_need(g,1);
        result[(c*G+g)*3+1]=s.maximum_need(g,1);
        result[(c*G+g)*3+2]=s.certified_base_need(g,1); // Cached: never bypass.
    }
}'''
    kernel = cuda.RawKernel(code,'prove',
        options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
        enable_cooperative_groups=True)
    shape=(cases,goods)
    args=tuple(cuda.asarray(a) for a in (local,roles,levels,elastic,ids,sold,transparency,params))
    targets=cuda.zeros(shape,cuda.float64);valid=cuda.zeros(shape,cuda.uint8)
    budget=cuda.zeros(shape,cuda.uint8);observations=cuda.zeros((cases,goods,4),cuda.float64)
    observed=cuda.zeros(shape,cuda.uint8);out=cuda.empty((cases,goods,3),cuda.float64)
    kernel((cases,),(32,),(*args,targets,valid,budget,observations,observed,out,
        np.int32(goods),np.int32(friends)))
    actual=cuda.asnumpy(out)
    certified=actual[:,:,0]>0.
    assert np.any(certified[:10]) and np.any(certified[10:20])
    assert np.all(actual[:,:,1][certified]>0.)
    assert not np.any(actual[:,:,2])
    assert not np.any(certified[20:23]) and not np.any(certified[24])


@pytest.mark.parametrize('goods,friends', [(3,4), (24,8), (100,100)])
@pytest.mark.parametrize('chunk,threads', [(1,64), (3,128), (128,256)])
@pytest.mark.parametrize('mode,cached,parallel', [('replicated',False,False),('warp',False,False),
    ('leader',False,False),('leader',True,False),('warp',False,True)])
def test_every_attempt(native,cuda,monkeypatch,goods,friends,chunk,threads,mode,cached,parallel):
    cls=partial(NeedPositivityBasketPopulation,predicate_mode=mode,cache_observations=cached,
        parallel_selected=parallel)
    trace_gate(native,cuda,monkeypatch,goods,friends,chunk,threads,cls)


@pytest.mark.parametrize('goods,friends', [(3,256), (100,30), (100,100), (129,8)])
@pytest.mark.parametrize('cls', [NeedPositivityBasketPopulation, NeedPositivityAuditPopulation])
def test_contacts_refills_and_repeated_actor_turns(native,cuda,goods,friends,cls):
    turn_gate(native,cuda,cls,goods,friends)


@pytest.mark.parametrize('pairwise,reserve', [(False,0.), (False,.5), (True,.5)])
@pytest.mark.parametrize('mode,cached,parallel', [('replicated',False,False),('warp',False,False),
    ('leader',False,False),('leader',True,False),('warp',False,True)])
def test_cycles_and_bounded_attempts(native,cuda,pairwise,reserve,mode,cached,parallel):
    cls=partial(NeedPositivityBasketPopulation,predicate_mode=mode,cache_observations=cached,
        parallel_selected=parallel)
    cycle_gate(native,cuda,cls,pairwise,reserve)


def test_failure(native,cuda):
    failure_gate(native,cuda,NeedPositivityBasketPopulation)


def test_checkpoint_resume(native,cuda,tmp_path):
    resume_gate(native,cuda,tmp_path,NeedPositivityBasketPopulation)


def test_unoptimized_warp_fallback(native,cuda):
    warp_gate(native,cuda,NeedPositivityBasketPopulation)


def test_cached_failure_resume_and_fallback(native,cuda,tmp_path):
    cls=partial(NeedPositivityBasketPopulation,predicate_mode='leader',cache_observations=True)
    failure_gate(native,cuda,cls)
    resume_gate(native,cuda,tmp_path,cls)
    warp_gate(native,cuda,cls)


@pytest.mark.parametrize('goods,friends', [(3,256), (100,30), (100,100), (129,8)])
def test_cached_missing_contacts_and_refill(native,cuda,goods,friends):
    cls=partial(NeedPositivityBasketPopulation,predicate_mode='leader',cache_observations=True)
    turn_gate(native,cuda,cls,goods,friends)


def test_parallel_selected_failure_resume_and_warp_fallback(native,cuda,tmp_path):
    cls=partial(NeedPositivityBasketPopulation,predicate_mode='warp',parallel_selected=True)
    failure_gate(native,cuda,cls)
    resume_gate(native,cuda,tmp_path,cls)
    warp_gate(native,cuda,cls)


@pytest.mark.parametrize('goods,friends', [(3,256), (100,30), (100,100), (129,8)])
def test_parallel_selected_contacts_refills(native,cuda,goods,friends):
    cls=partial(NeedPositivityBasketPopulation,predicate_mode='warp',parallel_selected=True)
    turn_gate(native,cuda,cls,goods,friends)


@pytest.mark.parametrize('extra', [
    ['--single-cta','--observation-delta'],
    ['--single-cta-threads','512'],
    ['--warp-team','--need-positivity'],
    ['--warp-team-threads','128'],
    ['--need-positivity-parallel-selected'],
    ['--need-positivity-mode','leader']])
def test_benchmark_requires_independent_explicit_candidate_options(monkeypatch,extra):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    import benchmark_basket_gpu_actor_graph as benchmark
    monkeypatch.setattr('sys.argv',['benchmark','--checkpoint','unused','--output','unused.json',*extra])
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2
