"""Session-local sufficient positive proof bit; no cached approximate quantity."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_need_positivity_probe import need_positivity_source
from .basket_gpu_session import specialize_session_source


def positive_proof_source(normal, *, attempt_capacity):
    if (not isinstance(attempt_capacity,int) or isinstance(attempt_capacity,bool)
            or attempt_capacity<1):
        raise ValueError('Proof cache requires allocated attempt capacity')
    source=need_positivity_source(normal,predicate_mode='warp',parallel_selected=True)

    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected positive proof cache anchor')
        source=source.replace(old,new)

    edit('    int G, F, history;','    int G, F, history; unsigned char* positive_proof;')
    edit('        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history};',
        '        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history,\n'
        f'        (unsigned char*)(trace+(long long){attempt_capacity}*10)'+'};')
    edit('        if(deal==2 || target_valid[good]) return false;',
        '        if(deal==2 || target_valid[good]) return false;\n'
        '        if(positive_proof[good]) return true;')
    edit('            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;',
        '            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;\n'
        '            s.positive_proof[g]=0;')
    edit('        if(g==need || g==offer) {',
        '        if(g==need || g==offer) {\n'
        '            s.positive_proof[g]=0;')
    edit('            chosen=row_minimum(chosen,reductions);\n            if(threadIdx.x==0) {',
        '            chosen=row_minimum(chosen,reductions);\n'
        '            if(threadIdx.x==0) {\n'
        '                // All warps have consumed the predicate before the single\n'
        '                // row owner publishes it. The commit grid barrier covers\n'
        '                // both need/offer invalidations, including replenishment.\n'
        '                if(positive) s.positive_proof[need]=1;')
    return source


class PositiveProofBasketPopulation(ActorGraphBasketPopulation):
    """Isolated exact experiment; original selected target and barriers intact."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        normal=(Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code=specialize_session_source(positive_proof_source(normal,
            attempt_capacity=self.session._attempt_capacity),self.goods,self.friends)
        self.experimental_session_sha256=hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel=self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
            self.session.scratch['trace']=self.cp.zeros(
                (self.session._attempt_capacity+(self.goods+79)//80,10),self.cp.float64)
        self.session.source_hash=self.experimental_session_sha256
        self.stats['positive_proof_cache']=True
