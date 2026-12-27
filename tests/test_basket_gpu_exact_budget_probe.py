from dataclasses import replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS,compare_states
from emergent_money.basket_gpu_exact_budget_probe import BUDGET_HELPERS,ExactBudgetBasketPopulation
from emergent_money.legacy_cycle import LegacyCycleRunner
from test_basket_gpu_actor_graph_probe import turns
from test_basket_gpu_population import clone,network_engine
from test_basket_gpu_session import cuda,native,fixture_engine


@pytest.mark.parametrize('goods',[3,100,129])
def test_exact_delta_guard_matches_every_ascending_sum_and_rejects_rounding(cuda,goods):
    rng = np.random.default_rng(2021)
    cases,steps = 256,64
    values = np.zeros((cases,goods),np.float32)
    for c in range(cases):
        low,span = int(rng.integers(-125,65)),int(rng.integers(0,38))
        values[c] = np.ldexp(rng.uniform(1.,2.,goods),rng.integers(low,low+span+1,goods)).astype(np.float32)
        values[c,rng.random(goods)<.2] = 0.
    values[0] = 0.
    values[1] = 1.
    values[1,0] = np.float32(2**53)
    values[2] = -1.
    values[3] = np.inf
    values[4] = np.nan
    values[5] = np.nextafter(np.float32(0),np.float32(1))
    indices = rng.integers(0,goods,(cases,steps),dtype=np.int32)
    updates = np.empty((cases,steps),np.float32)
    current,expected = values.copy(),np.empty((cases,steps+1),np.float64)
    def ascending(row):
        result = 0.
        for value in row: result += float(value)
        return result
    for c in range(cases):
        expected[c,0] = ascending(current[c])
        for i in range(steps):
            g = indices[c,i]
            next_value = np.float32(float(current[c,g])*1.125+float(np.finfo(np.float32).tiny))
            if c==1 and i==0: g=1;indices[c,i]=1;next_value=np.float32(2)
            updates[c,i] = next_value
            current[c,g] = next_value
            expected[c,i+1] = ascending(current[c])
    kernel = cuda.RawKernel('#include <cuda_runtime.h>\n'+BUDGET_HELPERS+'''
__device__ double wide(float value) {
    unsigned int bits=__float_as_uint(value),m=bits&0x7fffffu;
    if(!(bits&0x7f800000u) && m) return (bits&0x80000000u?-1.:1.)*(double)m*0x1p-149;
    return (double)value;
}
extern "C" __global__ void probe(float *values,const int *indices,const float *updates,
        double *cache,double *output,int *enabled,int G,int steps,int count) {
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=count) return;
    values+=c*G;cache+=c*(G+4);output+=c*(steps+1);enabled+=c*(steps+1);
    for(int g=0;g<G;++g) cache[4+g]=wide(values[g]);
    initialize_source_budget(cache,G);
    for(int step=0;step<=steps;++step) {
        if(step) {
            int g=indices[c*steps+step-1]; double next=wide(updates[c*steps+step-1]);
            update_source_budget(cache,G,g,next);values[g]=(float)next;
        }
        double reference=0.;for(int g=0;g<G;++g) reference+=wide(values[g]);
        output[step]=cache[1]?cache[0]:reference;enabled[step]=cache[1]!=0.;
    }
}''','probe',options=('--fmad=false','--ftz=false','--prec-div=true'))
    output,flags = cuda.empty(expected.shape,cuda.float64),cuda.empty(expected.shape,cuda.int32)
    kernel(((cases+127)//128,),(128,),(cuda.asarray(values),cuda.asarray(indices),cuda.asarray(updates),
        cuda.empty((cases,goods+4),cuda.float64),output,flags,np.int32(goods),np.int32(steps),np.int32(cases)))
    np.testing.assert_array_equal(cuda.asnumpy(output),expected)
    enabled = cuda.asnumpy(flags)
    assert enabled[0,0] and enabled[5,0] and np.any(enabled[6:])
    assert not np.any(enabled[1:5])
    if goods==3:
        assert expected[1,0] == 2**53 and expected[1,1] == 2**53+4


@pytest.mark.parametrize('goods,friends',[(3,4),(24,8),(100,30),(100,100),(129,8)])
@pytest.mark.parametrize('chunk,threads',[(1,64),(3,128),(128,256)])
def test_complete_turns_exact_against_rust(native,cuda,goods,friends,chunk,threads):
    engine = network_engine(goods=goods,friends=friends)
    LegacyCycleRunner(engine)._reset_cycle_state()
    gpu,oracle = ExactBudgetBasketPopulation(engine,actor_batch=8),clone(engine)
    events = turns([0,1,2,3,4,5,0,2,1])
    native.run_basket_agent_events(oracle,events)
    gpu.run_actor_events(events,attempt_chunk=chunk,threads=threads)
    actual = gpu.export_engine()
    assert not compare_states(actual,oracle)['mismatches']
    assert all(getattr(actual,n)==getattr(oracle,n) for n in COUNTERS)
    gpu.close_graphs()


@pytest.mark.parametrize('pairwise',[False,True])
@pytest.mark.parametrize('reserve',[0.,.5])
def test_three_complete_cycles_reports_history_subnormals_and_small_attempt_limit(native,cuda,pairwise,reserve):
    engine = fixture_engine(goods=9,friends=4,pairwise=pairwise,reserve=reserve)
    engine.config = replace(engine.config,experimental_endogenous_standardization_strength=.5,
        experimental_transparency_learning_mode='recent-count',experimental_storage_class_mode='mod3')
    engine.state.friend_sold[:,::2] = np.nextafter(np.float32(0),np.float32(1))
    gpu = ExactBudgetBasketPopulation(engine,actor_batch=8)
    for _ in range(3):
        a,b = gpu.step(),engine.step()
        actual = gpu.export_engine()
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert not compare_states(actual,engine)['mismatches']
        assert all(getattr(actual,n)==getattr(engine,n) for n in COUNTERS)
    gpu.max_attempts = 2
    gpu.run_actor_events(turns([0]))
    assert gpu.session._attempt_capacity>2
    gpu.close_graphs()
