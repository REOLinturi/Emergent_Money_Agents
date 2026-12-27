import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS,compare_states
from emergent_money.basket_gpu_observation_sum_probe import (SUM_GUARD_HELPERS,
    PARALLEL_SUM_HELPERS,ORDERED_OBSERVATION,observation_sum_source,
    ObservationSumBasketPopulation,SkipConsumptionObservationPopulation,
    CombinedObservationSumPopulation)
from emergent_money.basket_gpu_observation_fused_probe import (FusedObservationBasketPopulation,
    fused_observation_source)
from emergent_money.basket_gpu_common_update_gate_probe import (CommonUpdateGateBasketPopulation,
    CommonUpdateAuditPopulation)
from emergent_money.basket_gpu_accepted_commit_probe import AcceptedCommitBasketPopulation
from emergent_money.basket_gpu_live_bounds_probe import LiveBoundsBasketPopulation
from emergent_money.basket_gpu_frontier_certificate_probe import FrontierCertificateBasketPopulation
from emergent_money.basket_gpu_empty_consumption_probe import (EmptyConsumptionBasketPopulation,
    FusedEmptyConsumptionBasketPopulation,ScreenedConsumptionBasketPopulation)
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.long_run import load_checkpoint,save_checkpoint
from test_basket_gpu_actor_graph_probe import turns
from test_basket_gpu_population import clone,network_engine
from test_basket_gpu_session import cuda,native,fixture_engine


OWNER_TYPES=(ObservationSumBasketPopulation,SkipConsumptionObservationPopulation,
             CombinedObservationSumPopulation,FusedObservationBasketPopulation,
             CommonUpdateGateBasketPopulation,CommonUpdateAuditPopulation,AcceptedCommitBasketPopulation,
             LiveBoundsBasketPopulation,FrontierCertificateBasketPopulation,EmptyConsumptionBasketPopulation,
             FusedEmptyConsumptionBasketPopulation,ScreenedConsumptionBasketPopulation)


@pytest.mark.parametrize('mode',['guarded','skip-consumption','combined'])
def test_source_changes_only_guarded_observation_and_unused_consumption(mode):
    source=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code=observation_sum_source(source,mode)
    if mode=='skip-consumption':
        assert code.replace('if(deal!=2 && !observation_valid[need])','if(!observation_valid[need])')==source
        assert ORDERED_OBSERVATION in code
    else:
        assert ORDERED_OBSERVATION not in code
        assert 'if(!ve) {volume=0.;for(int f=0;f<F;++f)' in code
        assert 'if(!te) {tce=0.;for(int f=0;f<F;++f)' in code
    with pytest.raises(ValueError,match='source anchor'):
        observation_sum_source(source.replace('if(!observation_valid[need])','if(false)'), 'combined')


@pytest.mark.parametrize('mode',[None,'guarded','skip-consumption','combined','fused'])
def test_profiler_composes_after_the_selected_observation_source(monkeypatch,mode):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    from profile_basket_gpu_inner import instrument
    source=(root/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    if mode=='fused':
        source=fused_observation_source(source)
    elif mode:
        source=observation_sum_source(source,mode)
    code=instrument(source,observation_mode=mode)
    assert code.count('Key row_mark=threadIdx.x==0?diagnostic_timer():0;')==1
    assert 'profile[8+blockIdx.x*4]+=now-row_mark;' in code
    if mode in ('guarded','combined'):
        assert SUM_GUARD_HELPERS in code and PARALLEL_SUM_HELPERS in code
    elif mode!='fused':
        assert ORDERED_OBSERVATION in code


@pytest.mark.parametrize('friends',[1,3,17,30,100,129,256])
@pytest.mark.parametrize('threads',[64,128,256])
@pytest.mark.parametrize('integer_reduction',['native','shuffle'])
def test_exact_parallel_sum_properties_and_ordered_fallback(cuda,friends,threads,integer_reduction):
    cases=256
    rng=np.random.default_rng(2021+friends)
    limit=29-(friends-1).bit_length()
    sold=np.zeros((cases,friends),np.float32)
    tce=np.zeros_like(sold)
    ids=np.ones((cases,friends),np.int32)
    for c in range(cases):
        low=int(rng.integers(-149,91))
        span=int(rng.integers(0,39))
        exponents=rng.integers(low,min(low+span,127)+1,friends)
        sold[c]=np.ldexp(rng.uniform(1.,1.999,friends),exponents).astype(np.float32)
        tce[c]=np.ldexp(rng.uniform(1.,1.999,friends),rng.integers(-125,30,friends)).astype(np.float32)
        ids[c,rng.random(friends)<.2]=-1
        sold[c,rng.random(friends)<.2]=0.
    ids[:12]=1
    sold[0]=0.;sold[1]=-0.;sold[2]=1.;sold[2,0]=np.float32(2**53)
    sold[3]=-1.;sold[4]=np.inf;sold[5]=np.nan
    sold[6]=np.nextafter(np.float32(0),np.float32(1));tce[6]=sold[6]
    sold[7]=np.float32(1.+2**-23);sold[7,0]=np.float32(2**limit)
    sold[8]=sold[7];sold[8,0]=np.float32(2**(limit+1))
    sold[9]=1.;tce[9]=-1.
    sold[10]=1.;tce[10]=np.inf
    sold[11]=1.;tce[11]=np.nan
    sold[12]=-1.;tce[12]=np.nan;ids[12]=-1
    sold[13]=0.;tce[13]=np.nan  # No acceptance, so TCE is not summed.
    ids[14:18]=1
    sold[14]=np.float32(1.+2**-23)
    sold[14,::2]=np.ldexp(np.float32(2.-2**-23),limit)
    sold[15]=sold[14];sold[15,::2]*=np.float32(2.)
    sold[16]=np.finfo(np.float32).max;tce[16]=sold[16]
    sold[17]=np.finfo(np.float32).tiny;tce[17]=sold[17]
    expected=np.zeros((cases,4),np.float64)
    enabled=np.zeros((cases,2),np.int32)
    def safe(values):
        if any(not math.isfinite(v) or v<0. for v in values):return False
        exponents=[math.frexp(v)[1]-1 for v in values if v>0.]
        return not exponents or max(exponents)-min(exponents)<=limit
    for c in range(cases):
        volume_terms,tce_terms=[],[]
        for f in range(friends):
            if ids[c,f]<0:continue
            expected[c,0]+=1;v=float(sold[c,f]);expected[c,2]+=v;volume_terms.append(v)
            if v>0.:
                expected[c,1]+=1;w=float(tce[c,f]);expected[c,3]+=w;tce_terms.append(w)
        enabled[c]=safe(volume_terms),safe(tce_terms)
    helpers=PARALLEL_SUM_HELPERS
    if integer_reduction=='shuffle':
        # Compile the pre-Ampere fallback on this device as a separate proof.
        helpers=helpers.replace('#if __CUDA_ARCH__ >= 800','#if 0')
    code='#include <cuda_runtime.h>\n'+SUM_GUARD_HELPERS+helpers+'''
extern "C" __global__ void probe(const double *sold,const double *tce,const int *ids,
        double *out,int *enabled,int F) {
    int c=blockIdx.x;
    guarded_observation_sum(sold+c*F,tce+c*F,ids+c*F,F,out+c*4,enabled+c*2);
}'''
    kernel=cuda.RawKernel(code,'probe',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'))
    out,flags=cuda.empty(expected.shape,cuda.float64),cuda.empty(enabled.shape,cuda.int32)
    # Inputs are exactly widened f32: avoid CUDA float-conversion flushing in this proof harness.
    kernel((cases,),(threads,),(cuda.asarray(sold.astype(np.float64)),cuda.asarray(tce.astype(np.float64)),
        cuda.asarray(ids),out,flags,np.int32(friends)))
    actual=cuda.asnumpy(out)
    np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
    finite=~np.isnan(expected)
    np.testing.assert_array_equal(actual[finite].view(np.uint64),expected[finite].view(np.uint64))
    np.testing.assert_array_equal(cuda.asnumpy(flags),enabled)
    assert enabled[0,0] and enabled[1,0] and enabled[6,0] and enabled[7,0]
    assert not np.any(enabled[3:6,0]) and not np.any(enabled[9:12,1])
    if friends>1:
        assert not enabled[2,0] and not enabled[8,0]
        assert enabled[14,0] and not enabled[15,0]
        assert expected[2,2]==2**53


@pytest.mark.parametrize('owner_type',OWNER_TYPES)
@pytest.mark.parametrize('goods,friends',[(3,4),(24,8),(100,30),(100,100),(129,8),(3,256)])
def test_turns_in_native_order_with_missing_contacts_wide_ranges_and_refill(native,cuda,owner_type,goods,friends):
    engine=network_engine(goods=goods,friends=friends)
    engine.state.friend_id[::2,::2]=-1
    engine.state.friend_sold[:,::3]=np.nextafter(np.float32(0),np.float32(1))
    LegacyCycleRunner(engine)._reset_cycle_state()
    gpu,oracle=owner_type(engine,actor_batch=8),clone(engine)
    events=turns([0,1,2,3,4,5,0,2,1])
    native.run_basket_agent_events(oracle,events)
    gpu.run_actor_events(events)
    actual=gpu.export_engine()
    assert not compare_states(actual,oracle)['mismatches']
    assert all(getattr(actual,n)==getattr(oracle,n) for n in COUNTERS)
    gpu.close_graphs()


@pytest.mark.parametrize('owner_type',OWNER_TYPES)
@pytest.mark.parametrize('pairwise',[False,True])
@pytest.mark.parametrize('reserve',[0.,.5])
def test_three_cycles_reports_tiny_observations_and_empty_initial_contacts(native,cuda,owner_type,pairwise,reserve):
    engine=fixture_engine(goods=9,friends=4,pairwise=pairwise,reserve=reserve)
    engine.config=replace(engine.config,experimental_endogenous_standardization_strength=.5,
        experimental_transparency_learning_mode='recent-count',experimental_storage_class_mode='mod3')
    engine.state.friend_id[0]=-1
    engine.state.friend_sold[:,::2]=np.nextafter(np.float32(0),np.float32(1))
    gpu=owner_type(engine,actor_batch=8)
    for _ in range(3):
        a,b=gpu.step(),engine.step();actual=gpu.export_engine()
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert not compare_states(actual,engine)['mismatches']
        assert all(getattr(actual,n)==getattr(engine,n) for n in COUNTERS)
    bounded=ResidentBasketPopulation(gpu.export_engine())
    bounded.max_attempts=gpu.max_attempts=2
    bounded.session.capture['max_attempts']=2
    events=turns([0,1])
    bounded.run_actor_events(events);gpu.run_actor_events(events)
    actual,expected=gpu.export_engine(),bounded.export_engine()
    assert gpu.session._attempt_capacity>2
    assert not compare_states(actual,expected)['mismatches']
    assert all(getattr(actual,n)==getattr(expected,n) for n in COUNTERS)
    gpu.close_graphs()


@pytest.mark.parametrize('owner_type',OWNER_TYPES)
def test_nan_score_stops_before_publication_next_stage_or_actor(native,cuda,owner_type):
    engine=network_engine()
    expected=ResidentBasketPopulation(engine)
    with expected.stream:
        expected.state.sales_price[0,:]=np.nan
    expected.prepare_consumption(0);expected.stream.synchronize()
    gpu=owner_type(engine,actor_batch=4)
    with gpu.stream:
        gpu.state.sales_price[0,:]=np.nan
    with pytest.raises(FloatingPointError,match='NaN score'):
        gpu.run_actor_events(turns(range(4)))
    with gpu.stream:
        assert int(cuda.asnumpy(gpu._actor_graph.turn)[3])==0
        np.testing.assert_array_equal(cuda.asnumpy(gpu.core),cuda.asnumpy(expected.core))
        np.testing.assert_array_equal(cuda.asnumpy(gpu.state.friend_id),cuda.asnumpy(expected.state.friend_id))
    with pytest.raises(RuntimeError,match='re-import'):
        gpu.export_engine()
    with pytest.raises(RuntimeError,match='re-import'):
        gpu.run_actor_events(turns([1]))
    gpu.close_graphs()


@pytest.mark.parametrize('owner_type',OWNER_TYPES)
def test_warp_rows_uses_original_ordered_observation_without_extra_warming(native,cuda,owner_type):
    engine=network_engine(goods=24,friends=30)
    engine.state.friend_id[::2,::2]=-1
    engine.state.friend_sold[:,::3]=np.nextafter(np.float32(0),np.float32(1))
    LegacyCycleRunner(engine)._reset_cycle_state()
    gpu,oracle=owner_type(engine,actor_batch=4),clone(engine)
    gpu.session.warp_rows=True
    events=turns([0,1,2,3,0])
    native.run_basket_agent_events(oracle,events)
    gpu.run_actor_events(events)
    actual=gpu.export_engine()
    assert not compare_states(actual,oracle)['mismatches']
    assert all(getattr(actual,n)==getattr(oracle,n) for n in COUNTERS)
    gpu.close_graphs()


@pytest.mark.parametrize('owner_type',OWNER_TYPES)
def test_completed_checkpoint_resumes_on_rust_and_reimports_into_candidate(native,cuda,tmp_path,owner_type):
    oracle=fixture_engine(goods=9,friends=4,reserve=.5)
    gpu=owner_type(clone(oracle),actor_batch=4)
    assert gpu.step()==oracle.step()
    save_checkpoint(gpu.export_engine(),tmp_path/'saved',compressed=False)
    gpu.close_graphs()
    restored=load_checkpoint(tmp_path/'saved')
    assert not compare_states(restored,oracle)['mismatches']
    assert restored.cycle==oracle.cycle and restored.history==oracle.history
    assert restored.step()==oracle.step()
    assert not compare_states(restored,oracle)['mismatches']
    resumed=owner_type(restored,actor_batch=4)
    assert resumed.step()==oracle.step()
    actual=resumed.export_engine()
    assert not compare_states(actual,oracle)['mismatches']
    assert actual.history==oracle.history and actual.cycle==oracle.cycle
    assert all(getattr(actual,n)==getattr(oracle,n) for n in COUNTERS)
    resumed.close_graphs()
