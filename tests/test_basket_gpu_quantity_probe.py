from pathlib import Path

import hashlib
import numpy as np
import pytest

from emergent_money.basket_gpu_quantity_probe import QuantityBasketPopulation, quantity_source
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session, specialize_session_source
from emergent_money.agent_wave_probe import compare_states, COUNTERS
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session


def source():
    return (Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')


@pytest.mark.parametrize('sqrt,cap',[(True,False),(False,True),(True,True)])
def test_quantity_assembly_preserves_gains_and_only_skips_nonbinding_caps(sqrt,cap):
    code=quantity_source(source(),gain_sqrt=sqrt,cap_shortcut=cap)
    assert ('(int)(me>1. && them>1.)' in code)==sqrt
    assert ('cap>=available' in code)==cap
    with pytest.raises(ValueError,match='anchor'):
        quantity_source(code,gain_sqrt=sqrt,cap_shortcut=cap)


def test_root_identity_rejects_a_changed_input_precision():
    with pytest.raises(ValueError,match='widened f32'):
        quantity_source(source().replace('double me=(double)__fdiv_rn(','double me=__ddiv_rn('),gain_sqrt=True)


@pytest.mark.parametrize('seed',[19,41,2009])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('sqrt,cap',[(True,False),(False,True),(True,True)])
def test_every_attempt_and_commit_matches_native(cuda,native,seed,deal,sqrt,cap):
    engine=fixture_engine(seed)
    capture=capture_session(engine,0,native,deal_type=deal)
    gpu=ResidentBasketSession(capture)
    code=specialize_session_source(quantity_source(source(),gain_sqrt=sqrt,cap_shortcut=cap),gpu.goods,gpu.friends)
    gpu.kernel=cuda.RawKernel(code,'basket_session',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
        enable_cooperative_groups=True)
    gpu.source_hash=hashlib.sha256(code.encode()).hexdigest()
    compare_session(engine,native,deal=deal,reused=gpu,chunk=1)


def test_gain_sqrt_output_and_unrounded_gain_predicate_at_boundaries(cuda):
    values=np.array([0.,-1.,1e-6,np.nextafter(np.float32(1),np.float32(0)),1.,
        np.nextafter(np.float32(1),np.float32(np.inf)),4.,np.finfo(np.float32).max,
        np.inf,-np.inf,np.nan,np.nextafter(np.float32(0),np.float32(1))],np.float32)
    kernel=cuda.RawKernel('''
extern "C" __global__ void roots(const float* x,float* original,float* trial,int* original_gain,int* trial_gain,int N) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    const double input=(double)x[i],eps=(double)1.e-6f;
    const double root=sqrt(fmax(input,eps));
    original[i]=(float)root;
    trial[i]=__fsqrt_rn(fmaxf(x[i],1.e-6f));
    original_gain[i]=root>1.;trial_gain[i]=input>1.;
}
''','roots',options=('--fmad=false','--ftz=false','--prec-div=true'))
    data=cuda.asarray(values)
    a,b=cuda.empty_like(data),cuda.empty_like(data)
    ga,gb=cuda.empty(values.size,cuda.int32),cuda.empty(values.size,cuda.int32)
    kernel((1,),(64,),(data,a,b,ga,gb,np.int32(values.size)))
    np.testing.assert_array_equal(cuda.asnumpy(a).view(np.uint32),cuda.asnumpy(b).view(np.uint32))
    np.testing.assert_array_equal(cuda.asnumpy(ga),cuda.asnumpy(gb))
    assert float(cuda.asnumpy(b)[5])==1. and int(cuda.asnumpy(gb)[5])==1


def test_nonbinding_cap_shortcut_exact_over_extreme_double_ranges(cuda):
    rng=np.random.default_rng(2011)
    count=65536
    values=np.ldexp(rng.uniform(.5,1,(5,count)),rng.integers(-1022,1024,(5,count))).astype(np.float64)
    # available / denominator, target cap, peer need cap, peer acceptance cap.
    values[:, :10]=np.array([
        [0,-0.,1,2,10,np.inf,np.nan,1e-300,1e300,1],
        [1,1,1,1,1,np.inf,1,1e300,1e-300,np.nan],
        [1,1,1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1,1,1],
        [0,-0.,1,1,10,np.inf,np.nan,1e-300,1e300,1],
    ],np.float64)
    kernel=cuda.RawKernel('''
extern "C" __global__ void caps(const double* x,double* result,int* reason,int N) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    const double available=x[i],denominator=fmax(x[N+i],(double)1.e-6f);
    for(int trial=0;trial<2;++trial) {
        double quantity=available/denominator;
        int why=0;
        if(quantity<=.1) why=1;
        else {
            quantity=fmin(quantity,x[2*N+i]);quantity=fmin(quantity,x[3*N+i]);
            if(quantity<=.1) why=2;
            else {
                const double cap=x[4*N+i];
                if(!trial || !(isfinite(available) && isfinite(denominator) && cap>=available))
                    quantity=fmin(quantity,cap/denominator);
                if(quantity<=.1) why=3;
                else {quantity=(double)(float)(quantity-.01);if(quantity<.1) why=5;}
            }
        }
        result[trial*N+i]=quantity;reason[trial*N+i]=why;
    }
}
''','caps',options=('--fmad=false','--ftz=false','--prec-div=true'))
    data=cuda.asarray(values)
    result=cuda.empty((2,count),cuda.float64)
    reason=cuda.empty((2,count),cuda.int32)
    kernel(((count+255)//256,),(256,),(data,result,reason,np.int32(count)))
    result,reason=cuda.asnumpy(result),cuda.asnumpy(reason)
    np.testing.assert_array_equal(result[0].view(np.uint64),result[1].view(np.uint64))
    np.testing.assert_array_equal(reason[0],reason[1])


@pytest.mark.parametrize('sqrt,cap',[(True,False),(False,True),(True,True)])
def test_complete_three_small_cycles_match_rust(native,cuda,sqrt,cap):
    engine=fixture_engine(goods=9,friends=4)
    gpu=QuantityBasketPopulation(engine,gain_sqrt=sqrt,cap_shortcut=cap)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(engine,actual)['mismatches']
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
