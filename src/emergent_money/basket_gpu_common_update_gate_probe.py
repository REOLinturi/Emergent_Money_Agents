"""Skip common-list maintenance only when all updated mask bits stay identical."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_observation_sum_probe import observation_sum_source
from .basket_gpu_session import specialize_session_source


MASK_UPDATE = '''            own[g]=s.at(STOCK,0,g)>__fadd_rn(s.effective(0,g),1.f);
            supply[f*G+g]=s.at(STOCK,row,g)>__fadd_rn(s.effective(row,g),1.f);
            float cap=s.roles[row*G+g]==11?__fsub_rn(s.at(LIMIT,row,g),1.f):__fsub_rn(s.effective(row,g),1.f);
            accept[f*G+g]=s.at(STOCK,row,g)<cap;'''

GATED_MASK_UPDATE = '''            const bool next_own=s.at(STOCK,0,g)>__fadd_rn(s.effective(0,g),1.f);
            supply[f*G+g]=s.at(STOCK,row,g)>__fadd_rn(s.effective(row,g),1.f);
            float cap=s.roles[row*G+g]==11?__fsub_rn(s.at(LIMIT,row,g),1.f):__fsub_rn(s.effective(row,g),1.f);
            const bool next_accept=s.at(STOCK,row,g)<cap;
            // This lane owns both bits: compare before replacing, without a race.
            if(next_own!=(bool)own[g] || next_accept!=(bool)accept[f*G+g]) atomicOr(common_dirty,1);
            own[g]=next_own;accept[f*G+g]=next_accept;'''

CALL = '''                invalidate_after_trade(s,commit,deal,pairwise,raw_keys,forbidden,dirty,
                    own,supply,accept,frontiers,best,deps);
                update_common_pairs(own,accept,common,G,F,commit.need,commit.offer);'''


def common_update_source(source, *, audit=False):
    source=observation_sum_source(source,'combined')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError('Unexpected common-update gate anchor')
        source=source.replace(old,new)
    edit('Key* best, const unsigned int* deps) {',
         'Key* best, const unsigned int* deps, int* common_dirty) {')
    edit(MASK_UPDATE,GATED_MASK_UPDATE)
    edit('    __shared__ TradeCommit commit;',
         '    __shared__ TradeCommit commit;\n    __shared__ int common_dirty;')
    edit('                commit_accounting(s,commit,deal,threadIdx.x,times,tce_cost,activity,purchased,sold,totals);',
         '                if(threadIdx.x==0) common_dirty=0;\n'
         '                commit_accounting(s,commit,deal,threadIdx.x,times,tce_cost,activity,purchased,sold,totals);')
    update=CALL.replace('own,supply,accept,frontiers,best,deps);',
                        'own,supply,accept,frontiers,best,deps,&common_dirty);')
    if audit:
        observer='''                if(threadIdx.x==0) {
                    unsigned long long* counts=(unsigned long long*)(trace+(long long)max_attempts*10);
                    atomicAdd(counts,1ULL);if(common_dirty) atomicAdd(counts+1,1ULL);
                }
'''
        update=update.replace('                update_common_pairs(',observer+'                update_common_pairs(')
    else:
        update=update.replace('                update_common_pairs(',
                              '                if(common_dirty) update_common_pairs(')
    # invalidate_after_trade's EXISTING block barrier publishes common_dirty.
    # The audit always executes the original updater: observing is not gating.
    edit(CALL,update)
    return source


class CommonUpdateGateBasketPopulation(ActorGraphBasketPopulation):
    """Independent gate on the retained combined source, never on rejected fusion."""

    audit_common_updates=False

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        source=(Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code=specialize_session_source(common_update_source(source,audit=self.audit_common_updates),self.goods,self.friends)
        self.experimental_session_sha256=hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel=self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
            if self.audit_common_updates:
                self.session.scratch['trace']=self.cp.zeros((self.session._attempt_capacity+1,10),self.cp.float64)
                first=self.max_attempts*10
                self.common_update_counts=self.session.scratch['trace'].reshape(-1)[first:first+2].view(self.cp.uint64)


class CommonUpdateAuditPopulation(CommonUpdateGateBasketPopulation):
    audit_common_updates=True
