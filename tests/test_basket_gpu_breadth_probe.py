import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS, compare_states
from emergent_money.basket_gpu_breadth_probe import (BREADTH_HELPERS,
    BreadthTableBasketPopulation, breadth_table_source)
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.legacy_cycle import LegacyCycleRunner
from test_basket_gpu_actor_graph_probe import turns
from test_basket_gpu_population import clone, network_engine
from test_basket_gpu_session import cuda, native, fixture_engine


def test_only_exact_acceptance_expressions_and_initialization_change():
    source = (Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code = breadth_table_source(source)
    assert code.count('acceptance_root(breadth_table,F,known,accepting,breadth)') == 2
    assert 'return sqrt(breadth);' in code
    assert 'double value=known>0 ? (double)accepting/known : 0.;' in code
    assert 'for(int f=0;f<F;++f) known+=ids[f]>=0;' in code
    with pytest.raises(ValueError, match='source anchor'):
        breadth_table_source(source.replace('struct Local {', 'struct Unexpected {'))


def test_all_integer_fractions_and_roots_bit_exact_and_guard_fallbacks(cuda):
    friends = 256
    cases = [(known,k) for known in range(friends+1) for k in range(known+1)]
    table = cuda.empty((friends+1,2*friends+3),cuda.float64)
    prepare = cuda.RawKernel('#include <cuda_runtime.h>\n'+BREADTH_HELPERS+'''
extern "C" __global__ void prepare(double *tables,int F) {
    int known=blockIdx.x*blockDim.x+threadIdx.x;
    if(known>F) return;
    double *table=tables+known*(2*F+3);table[0]=known;
    for(int k=0;k<=known;++k) prepare_acceptance_entry(table,F,known,k);
}''','prepare',options=('--fmad=false','--ftz=false','--prec-div=true'))
    probe = cuda.RawKernel('#include <cuda_runtime.h>\n'+BREADTH_HELPERS+'''
extern "C" __global__ void probe(const double *tables,const int *queries,double *out,int F,int N) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    int stored=queries[i*3],known=queries[i*3+1],accepting=queries[i*3+2];
    const double *table=tables+stored*(2*F+3);
    double breadth=acceptance_breadth(table,F,known,accepting);
    out[2*i]=breadth;out[2*i+1]=acceptance_root(table,F,known,accepting,breadth);
}''','probe',options=('--fmad=false','--ftz=false','--prec-div=true'))
    queries = [(known,known,k) for known,k in cases]
    # Stored K mismatches, disabled initialization, and out-of-range k/K fall back.
    queries += [(0,7,3),(7,6,2),(3,0,0),(7,-1,0),(7,257,8),(7,7,8)]
    queries = np.asarray(queries,np.int32)
    expected = np.array([(float(k)/known if known>0 else 0.,
                         math.sqrt(float(k)/known) if known>0 else 0.)
                        for _,known,k in queries],np.float64)
    prepare((3,),(128,),(table,np.int32(friends)))
    out = cuda.empty(expected.shape,cuda.float64)
    probe(((len(queries)+127)//128,),(128,),
          (table,cuda.asarray(queries),out,np.int32(friends),np.int32(len(queries))))
    np.testing.assert_array_equal(cuda.asnumpy(out).view(np.uint64),expected.view(np.uint64))


@pytest.mark.parametrize('goods,friends',[(3,4),(24,8),(100,30),(100,100),(129,8)])
@pytest.mark.parametrize('chunk,threads',[(1,64),(3,128),(128,256)])
def test_complete_turns_missing_contacts_refill_exact_against_rust(native,cuda,goods,friends,chunk,threads):
    engine = network_engine(goods=goods,friends=friends)
    engine.state.friend_id[::2,::2] = -1
    engine.state.friend_sold[:,::2] = np.nextafter(np.float32(0),np.float32(1))
    LegacyCycleRunner(engine)._reset_cycle_state()
    gpu,oracle = BreadthTableBasketPopulation(engine,actor_batch=8),clone(engine)
    events = turns([0,1,2,3,4,5,0,2,1])
    native.run_basket_agent_events(oracle,events)
    gpu.run_actor_events(events,attempt_chunk=chunk,threads=threads)
    actual = gpu.export_engine()
    assert not compare_states(actual,oracle)['mismatches']
    assert all(getattr(actual,n)==getattr(oracle,n) for n in COUNTERS)
    gpu.close_graphs()


@pytest.mark.parametrize('pairwise',[False,True])
@pytest.mark.parametrize('biases',[(0.,0.),(1.,0.),(1.,.5)])
def test_three_cycles_reports_tiny_histories_no_contacts_and_smaller_attempt_capacity(native,cuda,pairwise,biases):
    liquidity,reserve = biases
    engine = fixture_engine(goods=9,friends=4,pairwise=pairwise,reserve=reserve)
    engine.config = replace(engine.config,experimental_local_liquidity_stock_bias=liquidity,
        experimental_endogenous_standardization_strength=.5,
        experimental_transparency_learning_mode='recent-count',experimental_storage_class_mode='mod3')
    engine.state.friend_id[0] = -1
    engine.state.friend_sold[:,::2] = np.nextafter(np.float32(0),np.float32(1))
    gpu = BreadthTableBasketPopulation(engine,actor_batch=8)
    for _ in range(3):
        a,b = gpu.step(),engine.step()
        actual = gpu.export_engine()
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert not compare_states(actual,engine)['mismatches']
        assert all(getattr(actual,n)==getattr(engine,n) for n in COUNTERS)
    bounded = ResidentBasketPopulation(gpu.export_engine())
    bounded.max_attempts = 2
    gpu.max_attempts = 2
    bounded.run_actor_events(turns([0,1]))
    gpu.run_actor_events(turns([0,1]))
    assert gpu.session._attempt_capacity>2
    actual,expected = gpu.export_engine(),bounded.export_engine()
    assert not compare_states(actual,expected)['mismatches']
    assert all(getattr(actual,n)==getattr(expected,n) for n in COUNTERS)
    gpu.close_graphs()
