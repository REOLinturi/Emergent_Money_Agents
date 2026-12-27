"""Exactness guard for sums of nonnegative, exactly widened f32 observations.

If n <= F and emax-emin <= 53-24-ceil(log2(F)), every subset sum has at most
53 significant bits on the common grid 2**(emin-23). Hence any f64 addition
tree AND every ascending partial sum are exact. Zeros do not widen the range.
Negative/nonfinite or wide-range terms must use the original ordered loop.
The guard applies to widened f32 terms, not arbitrary f64 numbers.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_session import specialize_session_source


SUM_GUARD_HELPERS = r'''
struct ObservationRange {int minimum,maximum,invalid;};
__device__ ObservationRange empty_observation_range() {return {999,-999,0};}
__device__ void include_observation(ObservationRange &r,double value) {
    if(!isfinite(value) || value<0.) {r.invalid=1;return;}
    if(value>0.) {
        int e=(int)(((unsigned long long)__double_as_longlong(value)>>52)&2047u)-1023;
        r.minimum=min(r.minimum,e);r.maximum=max(r.maximum,e);
    }
}
__device__ bool exact_observation_range(ObservationRange r,int F) {
    int bits=0;for(int n=F-1;n>0;n>>=1) ++bits;
    return F>0 && bits<=29 && !r.invalid &&
        (r.minimum==999 || r.maximum-r.minimum<=29-bits);
}
'''


PARALLEL_SUM_HELPERS = r'''
struct ObservationPartial {
    double volume,tce;int known,accepting;
    ObservationRange vr,tr;
};
__device__ ObservationPartial empty_observation_partial() {
    return {0.,0.,0,0,empty_observation_range(),empty_observation_range()};
}
__device__ ObservationPartial warp_observation_partial(ObservationPartial p) {
    for(int step=16;step>0;step/=2) {
        p.volume+=__shfl_down_sync(0xffffffff,p.volume,step);
        p.tce+=__shfl_down_sync(0xffffffff,p.tce,step);
    }
#if __CUDA_ARCH__ >= 800
    p.known=__reduce_add_sync(0xffffffff,p.known);
    p.accepting=__reduce_add_sync(0xffffffff,p.accepting);
    p.vr.minimum=__reduce_min_sync(0xffffffff,p.vr.minimum);
    p.vr.maximum=__reduce_max_sync(0xffffffff,p.vr.maximum);
    p.tr.minimum=__reduce_min_sync(0xffffffff,p.tr.minimum);
    p.tr.maximum=__reduce_max_sync(0xffffffff,p.tr.maximum);
    p.vr.invalid=__reduce_or_sync(0xffffffff,(unsigned int)p.vr.invalid);
    p.tr.invalid=__reduce_or_sync(0xffffffff,(unsigned int)p.tr.invalid);
#else
    for(int step=16;step>0;step/=2) {
        p.known+=__shfl_down_sync(0xffffffff,p.known,step);
        p.accepting+=__shfl_down_sync(0xffffffff,p.accepting,step);
        p.vr.minimum=min(p.vr.minimum,__shfl_down_sync(0xffffffff,p.vr.minimum,step));
        p.vr.maximum=max(p.vr.maximum,__shfl_down_sync(0xffffffff,p.vr.maximum,step));
        p.tr.minimum=min(p.tr.minimum,__shfl_down_sync(0xffffffff,p.tr.minimum,step));
        p.tr.maximum=max(p.tr.maximum,__shfl_down_sync(0xffffffff,p.tr.maximum,step));
        p.vr.invalid|=__shfl_down_sync(0xffffffff,p.vr.invalid,step);
        p.tr.invalid|=__shfl_down_sync(0xffffffff,p.tr.invalid,step);
    }
#endif
    return p;
}
__device__ void guarded_observation_sum(const double *sold,const double *transparency,
        const int *ids,int F,double *out,int *enabled=nullptr) {
    __shared__ ObservationPartial warps[8];
    ObservationPartial p=empty_observation_partial();
    for(int f=threadIdx.x;f<F;f+=blockDim.x) if(ids[f]>=0) {
        ++p.known;double v=sold[f];p.volume+=v;include_observation(p.vr,v);
        if(v>0.) {++p.accepting;p.tce+=transparency[f];include_observation(p.tr,transparency[f]);}
    }
    p=warp_observation_partial(p);
    if(threadIdx.x%32==0) warps[threadIdx.x/32]=p;
    __syncthreads();
    if(threadIdx.x<32) {
        p=threadIdx.x<blockDim.x/32?warps[threadIdx.x]:empty_observation_partial();
        p=warp_observation_partial(p);
        if(threadIdx.x==0) {
            bool ve=exact_observation_range(p.vr,F),te=exact_observation_range(p.tr,F);
            double volume=p.volume,tce=p.tce;
            // Guarded sums are exact in ANY grouping. All other terms retain
            // the original ascending additions; never subtract/add a delta.
            if(!ve) {volume=0.;for(int f=0;f<F;++f) if(ids[f]>=0) volume+=sold[f];}
            if(!te) {tce=0.;for(int f=0;f<F;++f) if(ids[f]>=0 && sold[f]>0.) tce+=transparency[f];}
            out[0]=p.known;out[1]=p.accepting;out[2]=volume;out[3]=tce;
            if(enabled) {enabled[0]=ve;enabled[1]=te;}
        }
    }
}
'''


ORDERED_OBSERVATION = '''                if(threadIdx.x==0) {
                    int known=0,accepting=0;double volume=0.,tce=0.;
                    // Preserve Rust's ascending friend-slot reduction order.
                    for(int f=0;f<F;++f) if(ids[f]>=0) {
                        ++known;double v=observed_sold[f];volume+=v;
                        if(v>0.) {++accepting;tce+=observed_tce[f];}
                    }
                    observations[4*need]=known;observations[4*need+1]=accepting;
                    observations[4*need+2]=volume;observations[4*need+3]=tce;
                    observation_valid[need]=1;
                }'''


def observation_sum_source(source,mode):
    if mode not in ('guarded','skip-consumption','combined'):
        raise ValueError('Unknown observation computational mode')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected observation-sum source anchor')
        source=source.replace(old,new)
    if mode!='skip-consumption':
        edit('struct Local {',SUM_GUARD_HELPERS+PARALLEL_SUM_HELPERS+'\nstruct Local {')
        edit(ORDERED_OBSERVATION,
             '                guarded_observation_sum(observed_sold,observed_tce,ids,F,observations+4*need);\n'
             '                if(threadIdx.x==0) observation_valid[need]=1;')
    if mode!='guarded':
        edit('            if(!observation_valid[need]) {',
             '            if(deal!=2 && !observation_valid[need]) {')
    return source


class ObservationSumBasketPopulation(ActorGraphBasketPopulation):
    """Independent computational experiment; no production dispatch change."""

    observation_mode='guarded'

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        source=(Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code=specialize_session_source(observation_sum_source(source,self.observation_mode),self.goods,self.friends)
        self.experimental_session_sha256=hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel=self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)


class SkipConsumptionObservationPopulation(ObservationSumBasketPopulation):
    observation_mode='skip-consumption'


class CombinedObservationSumPopulation(ObservationSumBasketPopulation):
    observation_mode='combined'
