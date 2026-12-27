from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_live_bounds_probe import SELECTED_BOUND_HELPER,live_bounds_source
from emergent_money.basket_gpu_observation_sum_probe import observation_sum_source
from test_basket_gpu_session import cuda


def test_only_selected_bounds_move_and_original_accounting_remains():
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    combined=observation_sum_source(normal,'combined')
    code=live_bounds_source(normal)
    assert code.count('__syncthreads();')==combined.count('__syncthreads();')
    assert code.count('session_barrier(grid);')==combined.count('session_barrier(grid);')
    assert code.count('__syncwarp(0xffffffff);')==combined.count('__syncwarp(0xffffffff);')+2
    accounting='        if(blockIdx.x==0) {\n            __syncthreads();'
    assert code[code.index(accounting):]==combined[combined.index(accounting):]
    first='                    int reason=0;'
    last='                    if(control[0]>=max_attempts) control[2]=1;'
    expected=combined[combined.index(first):combined.index(last)+len(last)]
    actual=code[code.index(first)-4:code.index(last)+len(last)]
    actual='\n'.join(line[4:] for line in actual.splitlines())
    actual=actual.replace('quantity=fmin(quantity,bound_operands[1]);',
        'quantity=fmin(quantity,((double)s.at(STOCK,row,need)-(double)s.effective(row,need))*incoming);')
    actual=actual.replace('''                            bool retailer=bound_retailer!=0;
                            double cap=bound_operands[2];''',
        '''                            bool retailer=roles[row*G+offer]==11;
                            double cap=retailer ? (double)__fsub_rn(s.at(LIMIT,row,offer),s.at(STOCK,row,offer)) :
                                (double)s.effective(row,offer)-(double)s.at(STOCK,row,offer);''')
    assert actual==expected
    for bad in ('commit.active=0;','__shared__ TradeCommit commit;'):
        with pytest.raises(ValueError,match='anchor'):
            live_bounds_source(normal.replace(bad,''))


@pytest.mark.parametrize('threads',[64,128,256])
def test_live_bound_bits_quantity_and_every_rejection_boundary(cuda,threads):
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    prefix=normal[:normal.index('__device__ void commit_accounting(')]
    cases,G,F=2048,3,1
    rng=np.random.default_rng(2033)
    values=np.ones((cases,17,F+1,G),np.float32)
    for field in (0,2,3):
        values[:,field]=np.ldexp(rng.uniform(1,2,(cases,F+1,G)),
            rng.integers(-126,90,(cases,F+1,G))).astype(np.float32)
    levels=rng.uniform(1,128,(cases,F+1)).astype(np.float32)
    elastic=np.ldexp(rng.uniform(1,2,(cases,G)),rng.integers(-126,90,(cases,G))).astype(np.float32)
    roles=np.where(rng.integers(0,2,(cases,F+1,G)),11,5).astype(np.int32)
    inputs=np.ldexp(rng.uniform(1,2,(cases,4)),rng.integers(-20,20,(cases,4)))
    # The first ten cases deliberately reach acceptance and every original reason,
    # including equality at each min-trade cap and post-cost f32 rounding.
    values[:16]=1.;levels[:16]=1.;elastic[:16]=1.;roles[:16]=11;inputs[:16]=1.
    inputs[:16,3]=50.
    values[:16,0,0,2]=100.;values[:16,0,1,0]=100.;values[:16,3,1,2]=201.
    values[1,0,0,2]=1.
    values[2,0,1,0]=1.
    values[3,3,1,2]=0.
    roles[4,1,2]=5;values[4,0,1,2]=2.
    values[5,0,0,2]=np.float32(1.6)
    values[6,0,0,2]=np.float32(1.5)
    values[7,0,1,0]=np.float32(1.5)
    values[8,3,1,2]=np.float32(1.5)
    roles[9,1,2]=5;values[9,2,1,2]=np.float32(1.5)
    values[10,2]=np.nextafter(np.float32(0),np.float32(1))
    values[11,2]=np.finfo(np.float32).tiny
    values[12,0]=np.finfo(np.float32).max
    values[13,2]=np.finfo(np.float32).max;levels[13]=128.
    values[14,0,1,2]=np.nan
    inputs[15,0]=float(np.float32(1e-6))
    code=prefix+SELECTED_BOUND_HELPER+'''
extern "C" __global__ void probe(float* a,const float* levels,const float* elastic,
    const int* roles,const double* inputs,double* reference,double* staged,int* flags) {
    const int c=blockIdx.x,need=0,offer=2,row=1;
    Local s={};s.a=a+c*17*2*3;s.levels=levels+c*2;s.elastic=elastic+c*3;
    s.roles=roles+c*2*3;s.G=3;s.F=1;
    const double ratio=inputs[c*4],incoming=inputs[c*4+1],outgoing=inputs[c*4+2],maximum=inputs[c*4+3];
    const double minimum=.5,cost=.2;
    __shared__ double operands[3];
    __shared__ int retailer;
    if(threadIdx.x==0) {
        double own=(((double)s.at(STOCK,0,offer)-(double)s.effective(0,offer))*outgoing);
        double peer=((double)s.at(STOCK,row,need)-(double)s.effective(row,need))*incoming;
        bool retail=s.roles[row*3+offer]==11;
        double cap=retail?(double)__fsub_rn(s.at(LIMIT,row,offer),s.at(STOCK,row,offer)):
            (double)s.effective(row,offer)-(double)s.at(STOCK,row,offer);
        double quantity=own/fmax(ratio,EPS);int reason=0;
        if(quantity<=minimum) reason=1;
        else {
            quantity=fmin(quantity,maximum);quantity=fmin(quantity,peer);
            if(quantity<=minimum) reason=2;
            else {
                quantity=fmin(quantity,cap/fmax(ratio,EPS));
                if(quantity<=minimum) reason=retail?3:4;
                else {quantity=(double)(float)(quantity-cost);if(quantity<minimum) reason=5;}
            }
        }
        double* r=reference+c*4;r[0]=own;r[1]=peer;r[2]=cap;r[3]=quantity;
        flags[c*4]=reason;flags[c*4+1]=(int)retail;
    }
    if(threadIdx.x<32) {
        prepare_selected_bound(s,need,offer,row,incoming,outgoing,operands,&retailer);
        __syncwarp(0xffffffff);
    }
    __syncthreads();
    if(threadIdx.x==0) {
        double quantity=operands[0]/fmax(ratio,EPS);int reason=0;
        if(quantity<=minimum) reason=1;
        else {
            quantity=fmin(quantity,maximum);quantity=fmin(quantity,operands[1]);
            if(quantity<=minimum) reason=2;
            else {
                quantity=fmin(quantity,operands[2]/fmax(ratio,EPS));
                if(quantity<=minimum) reason=retailer?3:4;
                else {quantity=(double)(float)(quantity-cost);if(quantity<minimum) reason=5;}
            }
        }
        double* p=staged+c*4;for(int i=0;i<3;++i) p[i]=operands[i];p[3]=quantity;
        flags[c*4+2]=reason;flags[c*4+3]=retailer;
    }
}'''
    kernel=cuda.RawKernel(code,'probe',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'))
    a,b=cuda.empty((cases,4),cuda.float64),cuda.empty((cases,4),cuda.float64)
    flags=cuda.empty((cases,4),cuda.int32)
    kernel((cases,),(threads,),(cuda.asarray(values),cuda.asarray(levels),cuda.asarray(elastic),
        cuda.asarray(roles),cuda.asarray(inputs),a,b,flags))
    x,y=cuda.asnumpy(a),cuda.asnumpy(b)
    np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
    finite_or_inf=~np.isnan(x)
    np.testing.assert_array_equal(x[finite_or_inf].view(np.uint64),y[finite_or_inf].view(np.uint64))
    actual=cuda.asnumpy(flags)
    np.testing.assert_array_equal(actual[:,:2],actual[:,2:])
    np.testing.assert_array_equal(actual[:10,0],np.array([0,1,2,3,4,5,1,2,3,4]))
