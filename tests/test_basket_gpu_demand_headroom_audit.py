from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states,COUNTERS
from emergent_money.basket_gpu_demand_headroom_audit import (
    DemandHeadroomAuditPopulation,NAMES,COUNTER_SLOTS,HISTOGRAMS,HELPERS,MARKED,
    audit_result,audit_slots,demand_headroom_source)
from emergent_money.basket_gpu_observation_delta_probe import (
    ObservationDeltaBasketPopulation,observation_delta_source)
from test_basket_gpu_session import cuda,native,fixture_engine
from test_basket_gpu_population import clone,network_engine
from test_basket_gpu_actor_graph_probe import (
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace as trace_gate)
from test_basket_gpu_observation_sum_probe import (
    test_turns_in_native_order_with_missing_contacts_wide_ranges_and_refill as turn_gate,
    test_three_cycles_reports_tiny_observations_and_empty_initial_contacts as cycle_gate,
    test_nan_score_stops_before_publication_next_stage_or_actor as failure_gate,
    test_completed_checkpoint_resumes_on_rust_and_reimports_into_candidate as resume_gate)


def normal_source():
    return (Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()


def test_instrumentation_preserves_original_tokens_barriers_and_capacity():
    base=observation_delta_source(normal_source(),attempt_capacity=11)
    source=demand_headroom_source(normal_source(),attempt_capacity=11)
    assert MARKED.sub('',source)==base
    for barrier in ('__syncthreads','session_barrier(grid)'):
        assert source.count(barrier)==base.count(barrier)
    assert 'trace+(long long)11*10+3*G' in source
    assert 'trace+(long long)max_attempts*10' not in source
    assert audit_slots(3)==24+2*COUNTER_SLOTS+4
    assert len(NAMES)==44
    for capacity in (True,0,1.5):
        with pytest.raises(ValueError):
            demand_headroom_source(normal_source(),attempt_capacity=capacity)
    with pytest.raises(ValueError):
        demand_headroom_source(normal_source().replace(
            'double* event=trace+(long long)control[0]*10;',
            'double* event=nullptr;'),attempt_capacity=11)


def test_counter_shape_and_certificates_are_checked():
    assert audit_result([0]*(2*COUNTER_SLOTS))['surplus']['counts']['accepted']==0
    with pytest.raises(ValueError):
        audit_result([])
    for key in ('maximum_queries','interval_violations','selected_positive','quantity_and_invalidation_proven'):
        values=[0]*(2*COUNTER_SLOTS);values[NAMES.index(key)]=1
        with pytest.raises(AssertionError):
            audit_result(values)


@pytest.mark.parametrize('friends',[4,30,100])
def test_outward_envelopes_cover_actual_device_maxima_in_both_stages(cuda,friends):
    cases,goods=256,3
    rng=np.random.default_rng(2009+friends)
    local=rng.uniform(0.,100.,(cases,17,friends+1,goods)).astype(np.float32)
    roles=np.full((cases,friends+1,goods),11,np.int32)
    levels=rng.uniform(1.,10.,(cases,friends+1)).astype(np.float32)
    elastic=rng.uniform(0.,5.,(cases,goods)).astype(np.float32)
    ids=np.ones((cases,friends),np.int32);ids[:,::3]=-1
    sold=np.ldexp(rng.uniform(0.,2.,(cases,friends,goods)),rng.integers(-140,70,(cases,friends,goods))).astype(np.float32)
    tce=rng.uniform(.01,1.,sold.shape).astype(np.float32)
    params=np.zeros((cases,8),np.float64)
    params[:,[0,2,3]]=rng.uniform(0.,10.,(cases,3))
    params[:,1]=1.;params[:,4]=.01;params[:,5]=2.;params[:,6:]=.5
    params[:20,0]=params[:20,3]=0.
    local[:10,0,0]=0.;local[:10,3,0]=1000.;local[:10,7,0]=1000.;local[:10,6,0]=0.
    local[10:20,0,0]=1000.;local[10:20,3,0]=10.
    local[20,0,0]=np.nan;local[21,3,0]=np.inf;local[22,3,0]=-1.
    local[23,4,0]=-1.;local[24,6,0]=np.inf
    params[25,0]=np.nan;params[26,3]=np.inf;params[27,2]=-1.
    for c in range(30,40):
        levels[c]=1.;local[c,2,0]=1.;local[c,3,0]=50.
        local[c,6,0]=0.;local[c,7,0]=100.;params[c,[0,2,3]]=0.
        local[c,0,0]=np.nextafter(np.float32(49.),np.float32(0. if c%2 else 100.)) if c%3 else 49.
    for c in range(40,50):
        levels[c]=1.;local[c,2,0]=np.float32(1e-20);local[c,3,0]=np.float32(1e38)
        local[c,6,0]=0.;local[c,7,0]=100.;params[c,[0,2,3]]=0.
        local[c,0,0]=np.nextafter(np.float32(1e38),np.float32(0.)) if c%2 else np.float32(1e38)
    for c in range(50,60):
        local[c,0,0]=0.;local[c,3,0]=1000.;local[c,7,0]=1000.;local[c,6,0]=0.
        params[c,3]=0.;params[c,0]=np.ldexp(1.,c-55)
        sold[c]=np.nextafter(np.float32(0),np.float32(1)) if c%2 else 1.
    code=demand_headroom_source(normal_source(),attempt_capacity=11)+r'''
extern "C" __global__ void envelopes(float *values,const int *roles,const float *levels,
        const float *elastic,const int *ids,float *sold,const float *tce,const double *params,
        double *targets,unsigned char *valid,unsigned char *budget,double *observations,
        unsigned char *observed,int *ranges,double *audit,double *result,int G,int F,int slots) {
    if(threadIdx.x) return;
    const int c=blockIdx.x;
    Local s={values+(long long)c*FIELD_COUNT*(F+1)*G,roles+c*(F+1)*G,levels+c*(F+1),
        elastic+c*G,ids+c*F,sold+c*F*G,tce+c*F*G,params+c*8,targets+c*G,valid+c*G,
        budget+c*G,observations+c*G*4,observed+c*G,G,F,15,ranges+c*G*6,audit+c*slots};
    for(int deal=1;deal<=2;++deal) for(int g=0;g<G;++g) {
        const DemandEnvelope bound=s.demand_envelope(g,deal);
        double* out=result+((c*2+deal-1)*G+g)*4;
        out[0]=bound.low;out[1]=bound.high;out[2]=bound.valid;out[3]=s.compute_maximum_need(g,deal);
    }
}'''
    kernel=cuda.RawKernel(code,'envelopes',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),enable_cooperative_groups=True)
    observations=np.zeros((cases,goods,4),np.float64)
    for c in range(cases):
        for f in range(friends):
            if ids[c,f]<0:continue
            observations[c,:,0]+=1;v=sold[c,f].astype(np.float64)
            observations[c,:,2]+=v
            observations[c,:,1]+=v>0.
            observations[c,:,3]+=np.where(v>0.,tce[c,f].astype(np.float64),0.)
    observed=np.ones((cases,goods),np.uint8);observed[::3]=0
    shape=(cases,goods)
    slots=2*COUNTER_SLOTS+5*goods+4
    args=tuple(cuda.asarray(a) for a in (local,roles,levels,elastic,ids,sold,tce,params))
    targets=cuda.zeros(shape,cuda.float64);valid=cuda.zeros(shape,cuda.uint8);budget=cuda.zeros(shape,cuda.uint8)
    ranges=cuda.zeros((cases,goods,6),cuda.int32);audit=cuda.zeros((cases,slots),cuda.float64)
    out=cuda.empty((cases,2,goods,4),cuda.float64)
    kernel((cases,),(32,),(*args,targets,valid,budget,cuda.asarray(observations),cuda.asarray(observed),ranges,audit,out,np.int32(goods),np.int32(friends),np.int32(slots)))
    actual=cuda.asnumpy(out)
    valid=actual[:,:,:,2]>0.
    assert np.all(actual[:,:,:,3][valid]>=actual[:,:,:,0][valid])
    assert np.all(actual[:,:,:,3][valid]<=actual[:,:,:,1][valid])
    assert np.any(actual[:10,0,:,0]>0.) and np.all(actual[10:20,0,:,1]==0.)
    assert not np.any(actual[20:28,0,:,2])
    assert np.any(np.isinf(actual[60:,0,:,1]))


def test_quantity_endpoint_certificate_uses_both_reason_and_rounded_value(cuda):
    rng=np.random.default_rng(2009)
    count=512
    values=rng.uniform(0.,100.,(count,6)).astype(np.float64)
    values[:,3:5]=np.sort(values[:,3:5],axis=1)
    values[:,5]=rng.uniform(values[:,3],values[:,4])
    values[:8]=[[10,10,10,.4,20,1],[10,.1,10,1,20,5],[10,10,.1,1,20,5],
                [10,10,10,10,20,15],[10,10,10,1,20,5],[1,1,1,1,2,1.5],
                [2,2,2,.5000000001,.5000000002,.50000000015],[1e38,1e38,1e38,1e38,1e39,1e39]]
    code=HELPERS+r'''
extern "C" __global__ void probe(const double* data,double* output) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=512) return;
    const double* x=data+6*i;double* out=output+7*i;
    const QuantityPlan low=audit_quantity_plan(x[0],x[1],x[2],x[3],.5,.5,1);
    const QuantityPlan high=audit_quantity_plan(x[0],x[1],x[2],x[4],.5,.5,1);
    const QuantityPlan middle=audit_quantity_plan(x[0],x[1],x[2],x[5],.5,.5,1);
    out[0]=low.value;out[1]=high.value;out[2]=middle.value;
    out[3]=low.reason;out[4]=high.reason;out[5]=middle.reason;
    out[6]=low.reason==high.reason && __double_as_longlong(low.value)==__double_as_longlong(high.value);
}'''
    kernel=cuda.RawKernel(code,'probe',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'))
    out=cuda.empty((count,7),cuda.float64)
    kernel((4,),(128,),(cuda.asarray(values),out))
    actual=cuda.asnumpy(out);proven=actual[:,6]>0.
    assert np.any(proven) and np.any(~proven)
    np.testing.assert_array_equal(actual[proven,0].view(np.uint64),actual[proven,2].view(np.uint64))
    np.testing.assert_array_equal(actual[proven,3],actual[proven,5])


def test_postcommit_margin_proof_covers_live_and_suppressed_branches(cuda):
    below=np.nextafter(3.,0.);above=np.nextafter(3.,4.)
    # low, high, actual maximum, quantity, remaining offer, pairwise, quantity proof
    cases=np.array([
        [4.,6.,5.,2.,0.,1.,1.],
        [2.,2.5,2.3,2.,0.,1.,1.],
        [2.,4.,3.,2.,0.,1.,1.],
        [2.,4.,3.,2.,0.,1.,0.],
        [2.,4.,3.,2.,0.,0.,1.],
        [2.,4.,3.,2.,1.,1.,1.],
        [3.,3.,3.,2.,0.,1.,1.],
        [0.,np.inf,3.,2.,0.,1.,0.],
        [below,below,below,2.,0.,1.,1.],
        [below,above,3.,2.,0.,1.,1.],
        [above,above,above,2.,0.,1.,1.],
    ],np.float64)
    goods,friends=3,1
    slots=2*COUNTER_SLOTS+5*goods+4
    code=demand_headroom_source(normal_source(),attempt_capacity=11)+r'''
extern "C" __global__ void margin_probe(const double* data,float* values,int* roles,
        float* levels,float* elastic,int* ids,float* sold,float* tce,double* params,
        double* targets,unsigned char* valid,unsigned char* budget,double* observations,
        unsigned char* observed,int* ranges,double* audit,unsigned long long* keys,
        unsigned char* forbidden,unsigned char* dirty,unsigned char* own,
        unsigned char* supply,unsigned char* accept,unsigned long long* frontiers,
        unsigned long long* best,unsigned int* deps,int slots) {
    const int c=blockIdx.x,G=3,F=1;
    const double* x=data+c*7;
    Local s={values+c*FIELD_COUNT*2*G,roles+c*2*G,levels+c*2,elastic+c*G,
        ids+c,sold+c*G,tce+c*G,params+c*8,targets+c*G,valid+c*G,budget+c*G,
        observations+c*G*4,observed+c*G,G,F,15,ranges+c*G*6,audit+c*slots};
    if(threadIdx.x==0) {
        s.at(STOCK,0,1)=(float)x[4];
        double* selected=s.audit+2*EM_AUDIT_COUNTER_SLOTS+5*G;
        selected[0]=x[6];selected[1]=x[0];selected[2]=x[1];
    }
    __syncthreads();
    TradeCommit commit={};commit.need=0;commit.offer=1;commit.row=1;commit.f=0;
    commit.quantity=x[3];commit.maximum=x[2];commit.indexes_active=1;
    invalidate_after_trade(s,commit,1,(int)x[5],keys+c*G*G,forbidden+c*G*G,
        dirty+c*G,own+c*G,supply+c*G,accept+c*G,frontiers+c*G,best+c*G,deps+c*G*G);
}'''.replace('EM_AUDIT_COUNTER_SLOTS',str(COUNTER_SLOTS))
    kernel=cuda.RawKernel(code,'margin_probe',options=(
        '--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),enable_cooperative_groups=True)
    count=len(cases)
    values=cuda.zeros((count,17,2,goods),cuda.float32)
    roles=cuda.full((count,2,goods),11,cuda.int32)
    levels=cuda.ones((count,2),cuda.float32);elastic=cuda.zeros((count,goods),cuda.float32)
    ids=cuda.zeros(count,cuda.int32);sold=cuda.zeros((count,goods),cuda.float32)
    tce=cuda.zeros_like(sold);params=cuda.zeros((count,8),cuda.float64)
    targets=cuda.zeros((count,goods),cuda.float64)
    flags=[cuda.zeros((count,goods),cuda.uint8) for _ in range(7)]
    valid,budget,observed,dirty,own,supply,accept=flags
    observations=cuda.zeros((count,goods,4),cuda.float64)
    ranges=cuda.zeros((count,goods,6),cuda.int32)
    audit=cuda.zeros((count,slots),cuda.float64)
    keys=cuda.full((count,goods,goods),2**64-1,cuda.uint64)
    forbidden=cuda.zeros((count,goods,goods),cuda.uint8)
    frontiers=cuda.zeros((count,goods),cuda.uint64)
    best=cuda.full((count,goods),2**64-1,cuda.uint64)
    deps=cuda.zeros((count,goods,goods),cuda.uint32)
    kernel((count,),(64,),(cuda.asarray(cases),values,roles,levels,elastic,ids,sold,tce,
        params,targets,valid,budget,observations,observed,ranges,audit,keys,forbidden,
        dirty,own,supply,accept,frontiers,best,deps,np.int32(slots)))
    counts=cuda.asnumpy(audit[:,:2*COUNTER_SLOTS].view(cuda.uint64))[:,COUNTER_SLOTS:]
    veto=cuda.asnumpy(forbidden)
    for i,(low,high,maximum,quantity,stock,pairwise,proof) in enumerate(cases):
        active=bool(pairwise and stock<1.)
        truth=maximum-quantity>=1.
        stable=not active or low-quantity>=1. or high-quantity<1.
        expected={
            'invalidation_margin_active':active,
            'invalidation_margin_true':active and truth,
            'invalidation_margin_false':active and not truth,
            'invalidation_ambiguous':active and not stable,
            'quantity_and_invalidation_proven':bool(proof and stable),
        }
        for name,value in expected.items():
            assert counts[i,NAMES.index(name)]==int(value),(i,name)
        assert bool(veto[i,0,1])==bool((not pairwise and stock<=1.) or (stock<1. and truth))


@pytest.mark.parametrize('goods,friends',[(3,4),(24,8),(100,30),(100,100),(129,8),(3,256)])
@pytest.mark.parametrize('chunk,threads',[(1,64),(3,128),(128,256)])
def test_every_attempt(native,cuda,monkeypatch,goods,friends,chunk,threads):
    trace_gate(native,cuda,monkeypatch,goods,friends,chunk,threads,DemandHeadroomAuditPopulation)


@pytest.mark.parametrize('goods,friends',[(3,256),(100,30),(100,100),(129,8)])
def test_contacts_refills_and_repeated_actors(native,cuda,goods,friends):
    turn_gate(native,cuda,DemandHeadroomAuditPopulation,goods,friends)


@pytest.mark.parametrize('pairwise,reserve',[(False,0.),(False,.5),(True,.5)])
def test_cycles_and_bounded_attempts(native,cuda,pairwise,reserve):
    cycle_gate(native,cuda,DemandHeadroomAuditPopulation,pairwise,reserve)


def test_failure_resume(native,cuda,tmp_path):
    failure_gate(native,cuda,DemandHeadroomAuditPopulation)
    resume_gate(native,cuda,tmp_path,DemandHeadroomAuditPopulation)


@pytest.mark.parametrize('lowered_limit',[False,True])
def test_counters_and_arena_match_exact_delta(native,cuda,lowered_limit):
    engine=network_engine(goods=24,friends=8)
    engine.state.friend_id[::2,::2]=-1
    engine.state.friend_sold[:,::3]=np.nextafter(np.float32(0),np.float32(1))
    normal=ObservationDeltaBasketPopulation(clone(engine),actor_batch=4)
    owner=DemandHeadroomAuditPopulation(clone(engine),actor_batch=4)
    if lowered_limit:
        normal.max_attempts=owner.max_attempts=2
    events=[(a,p) for a in (0,1,2,3,0,2,1) for p in range(5)]
    try:
        normal.run_actor_events(events);owner.run_actor_events(events)
        actual,wanted=owner.export_engine(),normal.export_engine()
        assert not compare_states(actual,wanted)['mismatches']
        assert all(getattr(actual,n)==getattr(wanted,n) for n in COUNTERS)
        result=owner.certificate_counts()
        assert sum(r['counts']['accepted'] for r in result.values())==actual._accepted_trade_count
        assert sum(r['counts']['accepted']+r['counts']['failed'] for r in result.values())==actual._proposed_trade_count
        assert result['surplus']['counts']['maximum_computations']>0
        if lowered_limit:
            assert actual._proposed_trade_count<=2*2*7
        with pytest.raises(ValueError,match='block rows'):
            owner.run_actor_events(events,warp_rows=True)
    finally:
        owner.close_graphs();normal.close_graphs()
