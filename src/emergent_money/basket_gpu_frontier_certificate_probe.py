"""Exact row-search omission using an eligible inclusive-frontier witness."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_observation_sum_probe import observation_sum_source
from .basket_gpu_session import ResidentBasketSession, specialize_session_source


FRONTIER_HELPER = r'''
__device__ Key certified_frontier(Key frontier,int need,const Key* raw_keys,
    const unsigned char* own,const unsigned char* supply,
    const unsigned char* accept,const unsigned char* forbidden,int G,int F) {
    if(frontier==0 || frontier==INVALID_KEY) return INVALID_KEY;
    const unsigned int local=(unsigned int)frontier;
    const int cells=F*G;
    if(local>=(unsigned int)cells || raw_keys[(long long)need*cells+local]!=frontier)
        return INVALID_KEY;
    const int f=local/G,offer=local%G;
    // The original inclusive lower bound excludes every smaller key. This
    // live witness proves the minimum without enumerating other alternatives.
    return own[offer] && supply[f*G+need] && accept[local] &&
        !forbidden[need*G+offer] ? frontier : INVALID_KEY;
}
'''


def frontier_certificate_source(source, *, audit=False, attempt_capacity=None):
    source=observation_sum_source(source,'combined')
    def edit(old,new,count=1):
        nonlocal source
        if source.count(old)!=count:
            raise ValueError('Unexpected frontier-certificate source anchor')
        source=source.replace(old,new)

    edit('__device__ Key row_minimum(',FRONTIER_HELPER+'\n__device__ Key row_minimum(')
    edit('                Key chosen=INVALID_KEY;','''                Key chosen=lane==0 && max_need>0.?
                    certified_frontier(frontiers[need],need,raw_keys,own,supply,accept,forbidden,G,F):INVALID_KEY;
                chosen=__shfl_sync(0xffffffff,chosen,0);''')
    edit('if(sorted && lane==0 && max_need>0.)','if(sorted && lane==0 && max_need>0. && chosen==INVALID_KEY)')
    edit('            __shared__ int start;','            __shared__ int start;\n            __shared__ Key witness;')
    edit('                max_need=s.maximum_need(need,deal); start=0;','''                max_need=s.maximum_need(need,deal); start=0;
                witness=max_need>0.?certified_frontier(frontiers[need],need,raw_keys,
                    own,supply,accept,forbidden,G,F):INVALID_KEY;''')
    edit('if(sorted && max_need>0.)','if(sorted && max_need>0. && witness==INVALID_KEY)')
    edit('            Key chosen=INVALID_KEY;','            Key chosen=witness;')
    edit('if(max_need>0. && !sorted)','if(max_need>0. && !sorted && chosen==INVALID_KEY)',2)
    edit('if(max_need>0. && sorted)','if(max_need>0. && sorted && chosen==INVALID_KEY)',2)
    edit('            chosen=row_minimum(chosen,reductions);',
         '            if(witness==INVALID_KEY) chosen=row_minimum(chosen,reductions);')
    if audit:
        if not isinstance(attempt_capacity,int) or isinstance(attempt_capacity,bool) or attempt_capacity<=0:
            raise ValueError('Audit requires allocated attempt capacity')
        # Separate diagnostic build; integer counters are never timed as a trial.
        edit('                int start=0;', '''                if(lane==0) {
                    Key* counts=(Key*)(trace+(long long)max_attempts*10);
                    atomicAdd(counts,1ULL);
                    if(max_need>0.) {atomicAdd(counts+1,1ULL);atomicAdd(counts+3,(Key)cells);}
                    if(chosen!=INVALID_KEY) {atomicAdd(counts+2,1ULL);atomicAdd(counts+4,(Key)cells);}
                }
                int start=0;''')
        edit('            Key chosen=witness;', '''            if(threadIdx.x==0) {
                Key* counts=(Key*)(trace+(long long)max_attempts*10);
                atomicAdd(counts,1ULL);
                if(max_need>0.) {atomicAdd(counts+1,1ULL);atomicAdd(counts+3,(Key)common[0]);}
                if(witness!=INVALID_KEY) {atomicAdd(counts+2,1ULL);atomicAdd(counts+4,(Key)common[0]);}
            }
            Key chosen=witness;''')
        edit('Key* counts=(Key*)(trace+(long long)max_attempts*10);',
            f'Key* counts=(Key*)(trace+(long long){attempt_capacity}*10);',2)
    return source


def _install(owner, *, population):
    normal=(Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    audit=getattr(owner,'audit_frontiers',False)
    session=owner.session if population else owner
    code=specialize_session_source(frontier_certificate_source(normal,audit=audit,
        attempt_capacity=session._attempt_capacity if audit else None),owner.goods,owner.friends)
    with owner.stream if population else owner.cp.cuda.get_current_stream():
        session.kernel=owner.cp.RawKernel(code,'basket_session',
            options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
            enable_cooperative_groups=True)
    digest=hashlib.sha256(code.encode()).hexdigest()
    if population:
        owner.experimental_session_sha256=digest
        if audit:
            with owner.stream:
                session.scratch['trace']=owner.cp.zeros((session._attempt_capacity+1,10),owner.cp.float64)
                first=session._attempt_capacity*10
                owner.frontier_counts=session.scratch['trace'].reshape(-1)[first:first+5].view(owner.cp.uint64)
    else:
        owner.source_hash=digest


class FrontierCertificateBasketPopulation(ActorGraphBasketPopulation):
    """Explicit isolated trial: all alternatives retained, no heuristic change."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        _install(self,population=True)


class FrontierCertificateSession(ResidentBasketSession):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        _install(self,population=False)


class FrontierCertificateAuditPopulation(FrontierCertificateBasketPopulation):
    audit_frontiers=True
