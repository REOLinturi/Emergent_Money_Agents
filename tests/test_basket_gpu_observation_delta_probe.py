from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_observation_delta_probe import (
    ObservationDeltaBasketPopulation, ObservationDeltaAuditPopulation, observation_delta_source)
from emergent_money.basket_gpu_observation_sum_probe import CombinedObservationSumPopulation
from emergent_money.agent_wave_probe import COUNTERS, compare_states
from test_basket_gpu_population import clone, network_engine
from test_basket_gpu_session import cuda, native


def test_delta_source_capacity_guard_and_warp_fallback():
    source = (Path(__file__).resolve().parents[1] /
        'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code = observation_delta_source(source, attempt_capacity=11)
    assert 'trace+(long long)11*10' in code
    assert 'trace+(long long)max_attempts*10' not in code
    assert 'warp_rows?nullptr:' in code
    assert 'const bool valid=s.observation_ranges && deal!=2' in code
    assert 'out[2]=(out[2]-old_value)+value;' in code
    assert source.count('session_barrier(grid)') == code.count('session_barrier(grid)')
    with pytest.raises(ValueError):
        observation_delta_source(source, attempt_capacity=True)
    with pytest.raises(ValueError):
        observation_delta_source(source.replace('s.observation_valid[offer]=0;', 's.observation_valid[offer]=1;'), attempt_capacity=11)


@pytest.mark.parametrize('friends', [1,3,30,100,129,256])
@pytest.mark.parametrize('threads', [64,128,256])
def test_actual_cuda_delta_or_complete_fallback_repeated_updates(cuda, friends, threads):
    cases, updates = 160, 64
    rng = np.random.default_rng(2051 + friends)
    sold = np.zeros((cases, friends), np.float32)
    tce = np.zeros_like(sold)
    ids = np.ones((cases, friends), np.int32)
    for c in range(cases):
        low = int(rng.integers(-149, 94))
        exponents = rng.integers(low, min(low + int(rng.integers(0, 42)), 126) + 1, friends)
        sold[c] = np.ldexp(rng.uniform(1., 1.999, friends), exponents).astype(np.float32)
        tce[c] = np.ldexp(rng.uniform(1., 1.999, friends), rng.integers(-149, 20, friends)).astype(np.float32)
        sold[c, rng.random(friends) < .25] = 0.
        ids[c, rng.random(friends) < .2] = -1
    ids[:14] = 1
    sold[0] = 0.; sold[1] = 1.; sold[2] = -1.; sold[3] = np.inf; sold[4] = np.nan
    sold[5] = np.nextafter(np.float32(0), np.float32(1))
    sold[6] = np.finfo(np.float32).max; sold[7] = np.float32(2**24)
    sold[8] = 0.; tce[8] = np.inf
    sold[9] = 1.; tce[9] = np.nan
    sold[10] = 0.; tce[10] = -1.
    sold[11] = 1.; tce[11] = -1.
    limit = 29 - (friends-1).bit_length()
    sold[12] = np.float32(1.+2**-23); sold[12,0] = np.float32(2**limit)
    sold[13] = sold[12]; sold[13,0] = np.float32(2**(limit+1))
    source = (Path(__file__).resolve().parents[1] /
        'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code = observation_delta_source(source, attempt_capacity=11) + r'''
extern "C" __global__ void delta_property(float *raw,const float *transparency,const int *ids,
        double *out,double *expected,int *enabled,int F,int updates) {
    const int c=blockIdx.x;
    __shared__ double sold[256],tce[256],summary[4];
    __shared__ int ranges[6];
    for(int f=threadIdx.x;f<F;f+=blockDim.x) {
        sold[f]=observation_count(raw[c*F+f]);tce[f]=(double)transparency[c*F+f];
    }
    __syncthreads();
    guarded_observation_sum(sold,tce,ids+c*F,F,summary,nullptr,ranges);
    __syncthreads();
    if(threadIdx.x==0) for(int u=0;u<updates;++u) {
        const int f=(u*17+3)%F;
        const float old=raw[c*F+f],value=__fadd_rn(old,1.f);
        bool ok=false;
        if(ids[c*F+f]>=0) {
            raw[c*F+f]=value;sold[f]=observation_count(value);
            ok=update_observation_delta(summary,ranges,F,old,value,transparency[c*F+f]);
        }
        double fresh[4]={0.,0.,0.,0.};
        for(int k=0;k<F;++k) if(ids[c*F+k]>=0) {
            fresh[0]+=1.;fresh[2]+=sold[k];
            if(sold[k]>0.) {fresh[1]+=1.;fresh[3]+=tce[k];}
        }
        enabled[c*updates+u]=ok;
        for(int k=0;k<4;++k) {
            out[(c*updates+u)*4+k]=summary[k];expected[(c*updates+u)*4+k]=fresh[k];
        }
        // A failed certificate must publish nothing. Resume with an ordered
        // scan and newly bounded ranges, just like the full fallback.
        if(!ok) {
            ObservationRange vr=empty_observation_range(),tr=empty_observation_range();
            for(int k=0;k<F;++k) if(ids[c*F+k]>=0) {
                include_observation(vr,sold[k]);
                if(sold[k]>0.) include_observation(tr,tce[k]);
            }
            for(int k=0;k<4;++k) summary[k]=fresh[k];
            ranges[0]=vr.minimum;ranges[1]=vr.maximum;ranges[2]=vr.invalid;
            ranges[3]=tr.minimum;ranges[4]=tr.maximum;ranges[5]=tr.invalid;
        }
    }
}'''
    kernel = cuda.RawKernel(code, 'delta_property',
        options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'))
    out = cuda.empty((cases,updates,4), cuda.float64)
    expected = cuda.empty_like(out)
    flags = cuda.empty((cases,updates), cuda.int32)
    kernel((cases,), (threads,), (cuda.asarray(sold),cuda.asarray(tce),cuda.asarray(ids),
        out,expected,flags,np.int32(friends),np.int32(updates)))
    actual, reference, safe = cuda.asnumpy(out), cuda.asnumpy(expected), cuda.asnumpy(flags).astype(bool)
    np.testing.assert_array_equal(actual[safe].view(np.uint64), reference[safe].view(np.uint64))
    assert safe[0].any() and safe[1].all()
    assert not safe[2,0] and not safe[3:5].any()
    # Once fallback removes every negative term, a later certificate can
    # legitimately become valid again. Never retain a session-long veto.
    if friends > 1:
        assert not safe[13].all()
    # Failed updates leave the old aggregate intact, even on NaN/Inf gates.
    np.testing.assert_array_equal(actual[:,1:][~safe[:,1:]].view(np.uint64),
                                 reference[:,:-1][~safe[:,1:]].view(np.uint64))


@pytest.mark.parametrize('owner_type', [ObservationDeltaBasketPopulation, ObservationDeltaAuditPopulation])
@pytest.mark.parametrize('goods,friends,threads', [(3,4,64),(24,8,128),(100,30,128),
    (100,100,256),(129,8,128),(3,256,256)])
def test_delta_every_attempt_matches_normal_native(native,cuda,monkeypatch,owner_type,goods,friends,threads):
    from test_basket_gpu_actor_graph_probe import (
        test_every_attempt_of_both_sessions_matches_normal_native_verified_trace)
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace(
        native,cuda,monkeypatch,goods,friends,3,threads,owner_type)


@pytest.mark.parametrize('owner_type', [ObservationDeltaBasketPopulation, ObservationDeltaAuditPopulation])
@pytest.mark.parametrize('gate', ['test_turns_in_native_order_with_missing_contacts_wide_ranges_and_refill',
    'test_three_cycles_reports_tiny_observations_and_empty_initial_contacts',
    'test_nan_score_stops_before_publication_next_stage_or_actor',
    'test_warp_rows_uses_original_ordered_observation_without_extra_warming',
    'test_completed_checkpoint_resumes_on_rust_and_reimports_into_candidate'])
def test_delta_shared_state_boundary_gates(native,cuda,tmp_path,owner_type,gate):
    import test_basket_gpu_observation_sum_probe as gates
    function = getattr(gates, gate)
    kwargs = dict(native=native, cuda=cuda, owner_type=owner_type)
    if 'native_order' in gate:
        kwargs.update(goods=100, friends=100)
    elif 'three_cycles' in gate:
        kwargs.update(pairwise=True, reserve=.5)
    elif 'completed_checkpoint' in gate:
        kwargs.update(tmp_path=tmp_path)
    function(**kwargs)


def test_delta_audit_resets_metadata_and_smaller_attempt_limit(native,cuda):
    engine = network_engine(goods=24, friends=8)
    normal = CombinedObservationSumPopulation(clone(engine), actor_batch=4)
    trial = ObservationDeltaAuditPopulation(clone(engine), actor_batch=4)
    normal.max_attempts = trial.max_attempts = 2
    try:
        events = [(a,p) for a in (0,1,0,2,0) for p in range(5)]
        normal.run_actor_events(events)
        trial.run_actor_events(events)
        a,b = trial.export_engine(),normal.export_engine()
        assert not compare_states(a,b)['mismatches']
        assert all(getattr(a,k)==getattr(b,k) for k in COUNTERS)
        with trial.stream:
            commits,available,hits,scans = cuda.asnumpy(trial.delta_counts).tolist()
        assert 0 <= hits <= available <= commits <= a._accepted_trade_count
        assert scans >= 24*5
        assert trial.session._attempt_capacity > trial.max_attempts
    finally:
        normal.close_graphs();trial.close_graphs()
