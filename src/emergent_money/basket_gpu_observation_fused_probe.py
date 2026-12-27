"""Fuse raw observation reads into the retained exact guarded sum experiment."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_observation_sum_probe import PARALLEL_SUM_HELPERS,observation_sum_source
from .basket_gpu_session import specialize_session_source


def fused_sum_helpers(source=PARALLEL_SUM_HELPERS):
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected fused observation helper anchor')
        source=source.replace(old,new)
    edit('void guarded_observation_sum(const double *sold,const double *transparency,\n'
         '        const int *ids,int F,double *out,int *enabled=nullptr)',
         'void fused_observation_sum(const float *sold,const float *transparency,\n'
         '        const int *ids,int F,int G,int good,double *out,int *enabled=nullptr)')
    edit('++p.known;double v=sold[f];p.volume+=v;include_observation(p.vr,v);',
         '++p.known;double v=observation_count(sold[f*G+good]);p.volume+=v;include_observation(p.vr,v);')
    edit('if(v>0.) {++p.accepting;p.tce+=transparency[f];include_observation(p.tr,transparency[f]);}',
         'if(v>0.) {++p.accepting;double w=(double)transparency[f*G+good];p.tce+=w;include_observation(p.tr,w);}')
    edit('if(!ve) {volume=0.;for(int f=0;f<F;++f) if(ids[f]>=0) volume+=sold[f];}',
         'if(!ve) {volume=0.;for(int f=0;f<F;++f) if(ids[f]>=0) volume+=observation_count(sold[f*G+good]);}')
    edit('if(!te) {tce=0.;for(int f=0;f<F;++f) if(ids[f]>=0 && sold[f]>0.) tce+=transparency[f];}',
         'if(!te) {tce=0.;for(int f=0;f<F;++f) if(ids[f]>=0 && observation_count(sold[f*G+good])>0.) tce+=(double)transparency[f*G+good];}')
    return source


FUSED_SUM_HELPERS=fused_sum_helpers()

STAGED_OBSERVATION = '''                // Widen independent observations here; only the exact ordered
                // f64 additions remain serial below, including subnormals.
                for(int f=threadIdx.x;f<F;f+=blockDim.x) {
                    observed_sold[f]=observation_count(sold[f*G+need]); observed_tce[f]=(double)raw_tce[f*G+need];
                }
                __syncthreads();
                guarded_observation_sum(observed_sold,observed_tce,ids,F,observations+4*need);'''


def fused_observation_source(source):
    source=observation_sum_source(source,'combined')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected fused observation source anchor')
        source=source.replace(old,new)
    edit(PARALLEL_SUM_HELPERS,FUSED_SUM_HELPERS)
    edit('    __shared__ double observed_sold[256], observed_tce[256];\n','')
    edit(STAGED_OBSERVATION,
         '                fused_observation_sum(sold,raw_tce,ids,F,G,need,observations+4*need);')
    return source


class FusedObservationBasketPopulation(ActorGraphBasketPopulation):
    """Isolated computation only; the combined population is the control."""

    observation_mode='fused'

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        source=(Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code=specialize_session_source(fused_observation_source(source),self.goods,self.friends)
        self.experimental_session_sha256=hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel=self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
