from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_accepted_commit_probe import ACCEPTED_FIELDS,accepted_commit_source
from emergent_money.basket_gpu_observation_sum_probe import observation_sum_source
from test_basket_gpu_session import cuda


def test_only_accepted_fields_move_after_original_winner_quantity_and_rejection():
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    combined=observation_sum_source(normal,'combined')
    code=accepted_commit_source(normal)
    assert code.count('__syncthreads();')==combined.count('__syncthreads();')
    assert code.count('session_barrier(grid);')==combined.count('session_barrier(grid);')
    assert code.count('__syncwarp(0xffffffff);')==combined.count('__syncwarp(0xffffffff);')+1
    selected='                    double ratio='
    accepted='                        ++control[1];'
    start=combined.index(selected);end=combined.index(accepted)+len(accepted)
    assert code[code.index(selected):code.index(accepted)+len(accepted)]==combined[start:end]
    assert code.index('if(commit.active) prepare_accepted_fields')<code.index('                commit_accounting(s,commit,deal,threadIdx.x,')
    with pytest.raises(ValueError,match='anchor'):
        accepted_commit_source(normal.replace('    __shared__ TradeCommit commit;',''))


@pytest.mark.parametrize('threads',[64,128,256])
def test_all_accepted_fields_and_gain_flags_match_original_bits(cuda,threads):
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    prefix=normal[:normal.index('__device__ void commit_accounting(')]
    cases,G,F=2048,3,1
    rng=np.random.default_rng(2032)
    values=np.ones((cases,17,F+1,G),np.float32)
    values[:,4:6]=np.ldexp(rng.uniform(1,2,(cases,2,F+1,G)),
        rng.integers(-20,70,(cases,2,F+1,G))).astype(np.float32)
    # Exact gain threshold and all-one/root cases; ordinary trading prices stay
    # positive. Include values close to EPS and f32 magnitude limits separately.
    values[:8,4:6]=1.
    values[1,4,0,0]=np.nextafter(np.float32(1),np.float32(np.inf))
    values[2,4,0,0]=np.nextafter(np.float32(1),np.float32(0))
    values[1:3,4,1,2]=np.nextafter(np.float32(1),np.float32(np.inf))
    values[3,4:6]=np.float32(1e-6)
    values[4,4:6]=np.finfo(np.float32).tiny
    values[5,4:6]=np.finfo(np.float32).max
    inputs=np.ldexp(rng.uniform(1,2,(cases,3)),rng.integers(-20,20,(cases,3)))
    inputs[:8]=1.
    quantities=rng.uniform(.5,1e8,cases)
    # Reference is the exact original device instruction sequence, not a changed
    # f32 gain-root identity or CPU reinterpretation of device casts.
    code=prefix+ACCEPTED_FIELDS+'''
extern "C" __global__ void probe(float *a,const double *inputs,const double *quantities,
    double *reference,double *parallel,int *flags) {
    const int c=blockIdx.x,need=0,offer=2,row=1,G=3,F=1;
    __shared__ TradeCommit commit;
    Local s={};s.a=a+c*17*2*3;s.G=G;s.F=F;
    const double quantity=quantities[c],ratio=inputs[c*3],incoming=inputs[c*3+1],outgoing=inputs[c*3+2];
    if(threadIdx.x==0) {
        double out=quantity*ratio/fmax(outgoing,EPS),peer_out=quantity/fmax(incoming,EPS),peer_in=quantity*ratio;
        double me=(double)__fdiv_rn(s.at(BUY,0,need),fmaxf(__fmul_rn((float)(ratio/fmax(outgoing,EPS)),s.at(SELL,0,offer)),(float)EPS));
        double them=(double)__fdiv_rn(__fmul_rn(s.at(BUY,row,offer),(float)ratio),
            fmaxf(__fdiv_rn(s.at(SELL,row,need),fmaxf((float)incoming,(float)EPS)),(float)EPS));
        double cm=sqrt(fmax(me,EPS)),cf=sqrt(fmax(them,EPS));
        double mp=__fdiv_rn(s.at(BUY,0,need),(float)cm),ms=__fmul_rn(s.at(SELL,0,offer),(float)cm);
        double fp=__fdiv_rn(s.at(BUY,row,offer),(float)cf),fs=__fmul_rn(s.at(SELL,row,need),(float)cf);
        double *r=reference+c*7;r[0]=out;r[1]=peer_out;r[2]=peer_in;r[3]=mp;r[4]=ms;r[5]=fp;r[6]=fs;
        flags[c*2]=(int)(cm>1. && cf>1.);
        commit={};commit.need=need;commit.offer=offer;commit.row=row;
        commit.quantity=quantity;commit.peer_in=quantity*ratio;commit.gains=1;
    }
    if(threadIdx.x<32) {
        __syncwarp(0xffffffff);
        prepare_accepted_fields(s,commit,inputs+c*3);
    }
    __syncthreads();
    if(threadIdx.x==0) {
        double *p=parallel+c*7;p[0]=commit.out;p[1]=commit.peer_out;p[2]=commit.peer_in;
        p[3]=commit.mp;p[4]=commit.ms;p[5]=commit.fp;p[6]=commit.fs;
        flags[c*2+1]=commit.gains;
    }
}'''
    kernel=cuda.RawKernel(code,'probe',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'))
    a,b=cuda.empty((cases,7),cuda.float64),cuda.empty((cases,7),cuda.float64)
    flags=cuda.empty((cases,2),cuda.int32)
    kernel((cases,),(threads,),(cuda.asarray(values),cuda.asarray(inputs),cuda.asarray(quantities),a,b,flags))
    x,y=cuda.asnumpy(a),cuda.asnumpy(b)
    np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
    non_nan=~np.isnan(x)
    np.testing.assert_array_equal(x[non_nan].view(np.uint64),y[non_nan].view(np.uint64))
    actual_flags=cuda.asnumpy(flags)
    np.testing.assert_array_equal(actual_flags[:,0],actual_flags[:,1])
    assert actual_flags[1,0]==1 and actual_flags[2,0]==0
