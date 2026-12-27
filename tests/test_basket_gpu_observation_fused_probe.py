import math
from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_observation_fused_probe import (FUSED_SUM_HELPERS,
    STAGED_OBSERVATION,fused_observation_source,fused_sum_helpers)
from emergent_money.basket_gpu_observation_sum_probe import (PARALLEL_SUM_HELPERS,
    SUM_GUARD_HELPERS,observation_sum_source)
from test_basket_gpu_session import cuda


def test_fusion_only_removes_staging_and_reuses_original_guard_and_widening():
    path=Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu'
    normal=path.read_text()
    combined=observation_sum_source(normal,'combined')
    expected=combined.replace(PARALLEL_SUM_HELPERS,FUSED_SUM_HELPERS)
    expected=expected.replace('    __shared__ double observed_sold[256], observed_tce[256];\n','')
    expected=expected.replace(STAGED_OBSERVATION,
        '                fused_observation_sum(sold,raw_tce,ids,F,G,need,observations+4*need);')
    code=fused_observation_source(normal)
    assert code==expected and SUM_GUARD_HELPERS in code
    assert 'observation_count(sold[f*G+good])>0.' in code
    assert 'observed_sold' not in code and 'observed_tce' not in code
    assert code.count('__syncthreads();')==combined.count('__syncthreads();')-1
    with pytest.raises(ValueError,match='anchor'):
        fused_observation_source(code)
    with pytest.raises(ValueError,match='helper anchor'):
        fused_sum_helpers(PARALLEL_SUM_HELPERS.replace('double v=sold[f]','double v=0.'))


@pytest.mark.parametrize('friends',[1,3,17,30,100,129,256])
@pytest.mark.parametrize('threads',[64,128,256])
@pytest.mark.parametrize('integer_reduction',['native','shuffle'])
def test_strided_raw_reads_and_fallback_match_staged_and_cpu_bits(cuda,friends,threads,integer_reduction):
    cases,goods=256,3
    limit=29-(friends-1).bit_length()
    rng=np.random.default_rng(2029+friends)
    values=np.zeros((cases,friends),np.float32)
    transparency=np.zeros_like(values)
    ids=np.ones(values.shape,np.int32)
    for c in range(cases):
        low=int(rng.integers(-149,88))
        span=int(rng.integers(0,40))
        values[c]=np.ldexp(rng.uniform(1.,1.999,friends),rng.integers(low,low+span+1,friends)).astype(np.float32)
        transparency[c]=np.ldexp(rng.uniform(1.,1.999,friends),rng.integers(-149,50,friends)).astype(np.float32)
        ids[c,rng.random(friends)<.2]=-1
        values[c,rng.random(friends)<.2]=0.
    ids[:18]=1
    values[0]=0.;values[1]=-0.;values[2]=1.;values[2,0]=np.float32(2**53)
    values[3]=-1.;values[4]=np.inf;values[5]=np.nan
    values[6]=np.nextafter(np.float32(0),np.float32(1));transparency[6]=values[6]
    values[7]=np.float32(1.+2**-23);values[7,::2]=np.ldexp(np.float32(2.-2**-23),limit)
    values[8]=values[7];values[8,::2]*=np.float32(2.)
    values[9]=1.;transparency[9]=-1.
    values[10]=1.;transparency[10]=np.inf
    values[11]=1.;transparency[11]=np.nan
    values[12]=-1.;transparency[12]=np.nan;ids[12]=-1
    values[13]=0.;transparency[13]=np.nan
    values[14]=np.finfo(np.float32).max;transparency[14]=values[14]
    values[15]=np.finfo(np.float32).tiny;transparency[15]=values[15]
    values[16]=np.nextafter(np.float32(0),np.float32(1));values[16,::2]*=-1.
    values[17]=1.;transparency[17]=np.nextafter(np.float32(0),np.float32(1))
    raw_sold=np.full((cases,friends,goods),np.nan,np.float32)
    raw_tce=np.full_like(raw_sold,np.nan)
    for c in range(cases):
        raw_sold[c,:,c%goods]=values[c];raw_tce[c,:,c%goods]=transparency[c]
    inputs=(cuda.asarray(raw_sold),cuda.asarray(raw_tce),cuda.asarray(ids))
    # Retain the original bare TCE cast. The codegen audit confirms CuPy appends
    # ftz=true after requested ftz=false; this is not a fusion-induced change.
    cast=cuda.RawKernel('''
extern "C" __global__ void cast_tce(const float *raw,double *out,int F,int G,int N) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N) {int c=i/F,f=i%F;out[i]=(double)raw[(c*F+f)*G+c%G];}
}''','cast_tce',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'))
    converted=cuda.empty(transparency.shape,cuda.float64)
    cast(((cases*friends+255)//256,),(256,),
        (inputs[1],converted,np.int32(friends),np.int32(goods),np.int32(cases*friends)))
    converted=cuda.asnumpy(converted)
    tiny=(np.abs(transparency)>0.) & (np.abs(transparency)<np.finfo(np.float32).tiny)
    non_nan=~np.isnan(transparency)
    preserved=non_nan & ~tiny
    np.testing.assert_array_equal(converted[preserved].view(np.uint64),
        transparency.astype(np.float64)[preserved].view(np.uint64))
    assert np.all((converted[tiny]==0.) | (converted[tiny]==transparency[tiny].astype(np.float64)))
    np.testing.assert_array_equal(np.isnan(converted),np.isnan(transparency))
    expected=np.zeros((cases,4),np.float64)
    flags=np.zeros((cases,2),np.int32)
    def safe(terms):
        if any(not math.isfinite(v) or v<0. for v in terms):return False
        exponents=[math.frexp(v)[1]-1 for v in terms if v>0.]
        return not exponents or max(exponents)-min(exponents)<=limit
    for c in range(cases):
        volume,tce=[],[]
        for f in range(friends):
            if ids[c,f]<0:continue
            expected[c,0]+=1;v=float(values[c,f]);expected[c,2]+=v;volume.append(v)
            if v>0.:
                expected[c,1]+=1;w=float(converted[c,f]);expected[c,3]+=w;tce.append(w)
        flags[c]=safe(volume),safe(tce)
    path=Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu'
    source=path.read_text()
    widening=source[source.index('__device__ double observation_count('):source.index('\nenum Field')]
    results=[]
    for fused in (False,True):
        helpers=FUSED_SUM_HELPERS if fused else PARALLEL_SUM_HELPERS
        if integer_reduction=='shuffle':helpers=helpers.replace('#if __CUDA_ARCH__ >= 800','#if 0')
        body=('fused_observation_sum(sold+c*F*G,tce+c*F*G,ids+c*F,F,G,c%G,out+c*4,enabled+c*2);'
            if fused else '''__shared__ double sv[256],tv[256];
    for(int f=threadIdx.x;f<F;f+=blockDim.x) {
        sv[f]=observation_count(sold[(c*F+f)*G+c%G]);tv[f]=(double)tce[(c*F+f)*G+c%G];
    }
    __syncthreads();
    guarded_observation_sum(sv,tv,ids+c*F,F,out+c*4,enabled+c*2);''')
        code='#include <cuda_runtime.h>\n'+widening+SUM_GUARD_HELPERS+helpers+'''
extern "C" __global__ void probe(const float *sold,const float *tce,const int *ids,
        double *out,int *enabled,int F,int G) {
    int c=blockIdx.x;
'''+body+'\n}'
        kernel=cuda.RawKernel(code,'probe',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'))
        out,enabled=cuda.empty(expected.shape,cuda.float64),cuda.empty(flags.shape,cuda.int32)
        kernel((cases,),(threads,),(*inputs,out,enabled,np.int32(friends),np.int32(goods)))
        actual=cuda.asnumpy(out)
        np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
        non_nan=~np.isnan(expected)
        np.testing.assert_array_equal(actual[non_nan].view(np.uint64),expected[non_nan].view(np.uint64))
        np.testing.assert_array_equal(cuda.asnumpy(enabled),flags)
        results.append(actual)
    np.testing.assert_array_equal(results[0],results[1])
