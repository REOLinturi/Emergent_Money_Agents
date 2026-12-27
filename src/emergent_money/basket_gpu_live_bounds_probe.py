"""Isolated selected-dyad bound staging; no cross-trade cache or choice change."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_observation_sum_probe import observation_sum_source
from .basket_gpu_session import specialize_session_source


SELECTED_BOUND_HELPER = r'''
__device__ void prepare_selected_bound(Local s,int need,int offer,int row,
    double incoming,double outgoing,double* operands,int* receiving_retailer) {
    const int lane=threadIdx.x;
    if(lane<1 || lane>3) return;
    const int r=lane==1?0:row,g=lane==2?need:offer;
    const bool retailer=lane==3 && s.roles[r*s.G+g]==11;
    double value;
    if(retailer) value=(double)__fsub_rn(s.at(LIMIT,r,g),s.at(STOCK,r,g));
    else {
        const double current=(double)s.effective(r,g),stock=(double)s.at(STOCK,r,g);
        value=lane==3?current-stock:stock-current;
    }
    if(lane==1) value=value*outgoing;
    if(lane==2) value=value*incoming;
    operands[lane-1]=value;
    if(lane==3) *receiving_retailer=(int)retailer;
}
'''


def live_bounds_source(source):
    source=observation_sum_source(source,'combined')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected live-bound source anchor')
        source=source.replace(old,new)

    start='        if(tid==0) {\n            commit.active=0;\n            int need=reductions[0]'
    end='        if(blockIdx.x==0) {\n            __syncthreads();'
    quantity='                    double quantity=(((double)s.at(STOCK,0,offer)-(double)s.effective(0,offer))*outgoing)/fmax(ratio,EPS);'
    tail_end='                    if(control[0]>=max_attempts) control[2]=1;'
    for anchor in (start,end,quantity,tail_end):
        if source.count(anchor)!=1:
            raise ValueError('Unexpected live-bound planning anchor')
    original=source[source.index(start):source.index(end)]
    tail=original[original.index(quantity):original.index(tail_end)+len(tail_end)]
    replacements={
        quantity:'                    double quantity=bound_operands[0]/fmax(ratio,EPS);',
        'quantity=fmin(quantity,((double)s.at(STOCK,row,need)-(double)s.effective(row,need))*incoming);':
            'quantity=fmin(quantity,bound_operands[1]);',
        '''                            bool retailer=roles[row*G+offer]==11;
                            double cap=retailer ? (double)__fsub_rn(s.at(LIMIT,row,offer),s.at(STOCK,row,offer)) :
                                (double)s.effective(row,offer)-(double)s.at(STOCK,row,offer);''':
            '''                            bool retailer=bound_retailer!=0;
                            double cap=bound_operands[2];''',
    }
    for old,new in replacements.items():
        if tail.count(old)!=1:
            raise ValueError('Unexpected live-bound quantity anchor')
        tail=tail.replace(old,new)
    tail='\n'.join('    '+line for line in tail.splitlines())
    header='''        if(blockIdx.x==0 && threadIdx.x<32) {
            // Publish the final winner before any selected-dyad reads.
            __syncwarp(0xffffffff);
            const int lane=threadIdx.x;
            if(lane==0) commit.active=0;
            int need=reductions[0]==INVALID_KEY?-1:(int)(unsigned int)reductions[0];
            Key key=need<0?INVALID_KEY:best[need];
            if(need<0 || control[0]>=max_attempts) {if(lane==0) control[2]=1;}
            else {
                int local=(unsigned int)key,f=local/G,offer=local%G,row=f+1;
                double maximum=lane==0?s.maximum_need(need,deal):0.;
                maximum=__shfl_sync(0xffffffff,maximum,0);
                if(maximum<=0.) {if(lane==0) control[2]=1;}
                else {
                    float score=__uint_as_float(~(unsigned int)(key>>32));
                    int peer=(3+5*f)*G;
                    double incoming=quotes[peer+3*G+need], outgoing=quotes[peer+4*G+offer];
                    double ratio=0.;
                    if(lane==0) {
                        ratio=((double)s.at(SELL,row,need)/fmax((double)s.at(BUY,row,offer)*incoming,EPS)+
                            ((double)s.at(BUY,0,need)*outgoing)/fmax((double)s.at(SELL,0,offer),EPS))/2.;
                    } else prepare_selected_bound(s,need,offer,row,incoming,outgoing,
                        bound_operands,&bound_retailer);
                    // The original leader consumes these values before its unchanged
                    // cap/reason/rounding sequence. No new block/grid barrier.
                    __syncwarp(0xffffffff);
                    if(lane==0) {
'''
    edit(original,header+tail+'''
                    }
                }
            }
        }
''')
    edit('__device__ void commit_accounting(',SELECTED_BOUND_HELPER+'\n__device__ void commit_accounting(')
    edit('    __shared__ TradeCommit commit;',
        '    __shared__ TradeCommit commit;\n    __shared__ double bound_operands[3];\n    __shared__ int bound_retailer;')
    return source


class LiveBoundsBasketPopulation(ActorGraphBasketPopulation):
    """Explicit computational experiment on retained combined, not production."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        normal=(Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code=specialize_session_source(live_bounds_source(normal),self.goods,self.friends)
        self.experimental_session_sha256=hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel=self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
