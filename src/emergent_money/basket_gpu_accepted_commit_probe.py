"""Independent accepted-commit arithmetic after the original winner/live quantity."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_observation_sum_probe import observation_sum_source
from .basket_gpu_session import specialize_session_source


ACCEPTED_FIELDS = r'''
__device__ void prepare_accepted_fields(Local s,TradeCommit& c,const double* inputs) {
    const int lane=threadIdx.x;
    const double ratio=inputs[0],incoming=inputs[1],outgoing=inputs[2];
    if(lane<2) {
        const double numerator=lane==0?c.peer_in:c.quantity;
        const double denominator=lane==0?outgoing:incoming;
        const double value=numerator/fmax(denominator,EPS);
        if(lane==0) c.out=value;else c.peer_out=value;
    } else if(lane<4) {
        double gain;
        if(lane==2)
            gain=(double)__fdiv_rn(s.at(BUY,0,c.need),fmaxf(__fmul_rn((float)(ratio/fmax(outgoing,EPS)),s.at(SELL,0,c.offer)),(float)EPS));
        else
            gain=(double)__fdiv_rn(__fmul_rn(s.at(BUY,c.row,c.offer),(float)ratio),
                fmaxf(__fdiv_rn(s.at(SELL,c.row,c.need),fmaxf((float)incoming,(float)EPS)),(float)EPS));
        const double root=sqrt(fmax(gain,EPS));
        const float buy=lane==2?s.at(BUY,0,c.need):s.at(BUY,c.row,c.offer);
        const float sell=lane==2?s.at(SELL,0,c.offer):s.at(SELL,c.row,c.need);
        const double purchase=__fdiv_rn(buy,(float)root),sales=__fmul_rn(sell,(float)root);
        if(lane==2) {c.mp=purchase;c.ms=sales;}
        else {c.fp=purchase;c.fs=sales;}
        // Only false contributions write; publication uses the existing barrier.
        if(!(root>1.)) atomicAnd(&c.gains,0);
    }
}
'''


def accepted_commit_source(source):
    source=observation_sum_source(source,'combined')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected accepted-commit source anchor')
        source=source.replace(old,new)
    begin='                        double out=quantity*ratio/fmax(outgoing,EPS), peer_out=quantity/fmax(incoming,EPS), peer_in=quantity*ratio;'
    end='                            own_before,peer_need_before,peer_offer_before};'
    if source.count(begin)!=1 or source.count(end)!=1:
        raise ValueError('Unexpected accepted-commit arithmetic anchors')
    original=source[source.index(begin):source.index(end)+len(end)]
    edit(original,'''                        const float own_before=s.at(STOCK,0,need),peer_need_before=s.at(STOCK,row,need),peer_offer_before=s.at(STOCK,row,offer);
                        commit_inputs[0]=ratio;commit_inputs[1]=incoming;commit_inputs[2]=outgoing;
                        commit={1,need,offer,f,row,(int)indexes_active,1,
                            quantity,maximum,0.,0.,quantity*ratio,0.,0.,0.,0.,
                            own_before,peer_need_before,peer_offer_before};''')
    edit('__device__ void commit_accounting(',ACCEPTED_FIELDS+'\n__device__ void commit_accounting(')
    edit('    __shared__ TradeCommit commit;',
         '    __shared__ TradeCommit commit;\n    __shared__ double commit_inputs[3];')
    anchor='        if(blockIdx.x==0) {\n            __syncthreads();'
    edit(anchor,'''        if(blockIdx.x==0 && threadIdx.x<32) {
            // Warp zero waits for the original leader's accepted-plan publication.
            // Other warps wait at the ORIGINAL block barrier below.
            __syncwarp(0xffffffff);
            if(commit.active) prepare_accepted_fields(s,commit,commit_inputs);
        }
'''+anchor)
    return source


class AcceptedCommitBasketPopulation(ActorGraphBasketPopulation):
    """Explicit isolated performance trial; no speculative nonwinning calculations."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        normal=(Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code=specialize_session_source(accepted_commit_source(normal),self.goods,self.friends)
        self.experimental_session_sha256=hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel=self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
