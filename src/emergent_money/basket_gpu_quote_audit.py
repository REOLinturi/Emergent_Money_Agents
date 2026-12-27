"""Read-only audit of reuse potential for frozen session quote arithmetic."""
from __future__ import annotations

import numpy as np

from .basket_gpu_population import ResidentBasketPopulation

COUNT_NAMES=('attempts','accepted','last_ratio_key_hits','last_price_key_hits','sessions')
AUDIT_SOURCE='''
extern "C" __global__ void frozen_quote_reuse(const double* trace,const int* control,
                                            unsigned long long* totals,int G,int deal) {
    const int need=blockIdx.x*blockDim.x+threadIdx.x;
    if(need>=G) return;
    unsigned long long attempts=0,accepted=0,ratio_hits=0,price_hits=0;
    int last_ratio=-1,last_price=-1;
    for(int i=0;i<control[0];++i) {
        const double* event=trace+(long long)i*10;
        if((int)event[0]!=need) continue;
        const int key=(int)event[1]*G+(int)event[2];
        ++attempts;ratio_hits+=key==last_ratio;last_ratio=key;
        if((int)event[3]==0) {++accepted;price_hits+=key==last_price;last_price=key;}
    }
    unsigned long long* output=totals+(deal-1)*5;
    atomicAdd(output,attempts);atomicAdd(output+1,accepted);
    atomicAdd(output+2,ratio_hits);atomicAdd(output+3,price_hits);
    if(need==0) atomicAdd(output+4,1ULL);
}
'''


def numpy_reuse_counts(trace,goods):
    """Independent audit oracle; no quote/quantity approximation."""
    last_ratio,last_price={},{}
    result=np.zeros(5,np.uint64)
    result[4]=1
    for event in trace:
        need=int(event[0]); key=int(event[1])*goods+int(event[2])
        result[0]+=1;result[2]+=last_ratio.get(need)==key;last_ratio[need]=key
        if int(event[3])==0:
            result[1]+=1;result[3]+=last_price.get(need)==key;last_price[need]=key
    return result


class FrozenQuoteReusePopulation(ResidentBasketPopulation):
    """Only read trace/control after the unchanged ordered publication."""

    def __init__(self,engine,**kwargs):
        super().__init__(engine,**kwargs)
        self.quote_audit_kernel=self.cp.RawKernel(AUDIT_SOURCE,'frozen_quote_reuse')
        with self.stream:
            self.quote_audit_counts=self.cp.zeros((2,5),self.cp.uint64)

    def _run_session(self,actor,deal_type,chunk,threads,**kwargs):
        result=super()._run_session(actor,deal_type,chunk,threads,**kwargs)
        self.quote_audit_kernel(((self.goods+127)//128,),(128,),
            (self.session.scratch['trace'],self.session.scratch['control'],
                self.quote_audit_counts,np.int32(self.goods),np.int32(deal_type)))
        return result
