"""Read-only live candidate rejection counts; not an economic/performance mode."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import specialize_session_source

COUNT_NAMES = ('visited', 'passed', 'mask_only', 'key_only', 'both_rejected', 'positive_dirty_rows',
    'invalid_score', 'below_frontier')
CLASSIFY_SOURCE = '''
__device__ __forceinline__ int predicate_bucket(bool mask_failed,bool key_failed) {
    return 1+(int)mask_failed+2*(int)key_failed;
}
'''


def key_first_source(source):
    """Reorder pure eligibility predicates; keep canonical keys and live masks."""
    old = '''                    if(!supply[f*G+need] || forbidden[need*G+offer]) continue;
                    const Key key=keys[(long long)need*cells+local];
                    if(key!=INVALID_KEY && key>=frontiers[need]) chosen=min(chosen,key);'''
    new = '''                    const Key key=keys[(long long)need*cells+local];
                    if(key==INVALID_KEY || key<frontiers[need]) continue;
                    if(!supply[f*G+need] || forbidden[need*G+offer]) continue;
                    chosen=min(chosen,key);'''
    if source.count(old) != 1:
        raise ValueError('Expected one original normal predicate-order anchor')
    return source.replace(old, new)


def audit_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one predicate-audit anchor: {old!r}')
        source = source.replace(old, new)

    edit('typedef unsigned long long Key;', 'typedef unsigned long long Key;\n'+CLASSIFY_SOURCE)
    edit('    const int cells=F*G;', '''    Key counts[8]={0,0,0,0,0,0,0,0};
    Key* profile=(Key*)(trace+(long long)max_attempts*10)+(deal-1)*8;
    const int cells=F*G;''')
    old = '''                for(int index=threadIdx.x;index<(int)common[0];index+=blockDim.x) {
                    const int local=common[index+1],f=local/G,offer=local%G;
                    if(!supply[f*G+need] || forbidden[need*G+offer]) continue;
                    const Key key=keys[(long long)need*cells+local];
                    if(key!=INVALID_KEY && key>=frontiers[need]) chosen=min(chosen,key);
                }'''
    edit(old, '''                if(threadIdx.x==0) ++counts[5];
                for(int index=threadIdx.x;index<(int)common[0];index+=blockDim.x) {
                    const int local=common[index+1],f=local/G,offer=local%G;
                    const bool mask_failed=!supply[f*G+need] || forbidden[need*G+offer];
                    const Key key=keys[(long long)need*cells+local];
                    const bool key_failed=key==INVALID_KEY || key<frontiers[need];
                    ++counts[0];++counts[predicate_bucket(mask_failed,key_failed)];
                    if(key==INVALID_KEY) ++counts[6]; else if(key<frontiers[need]) ++counts[7];
                    if(!mask_failed && !key_failed) chosen=min(chosen,key);
                }''')
    edit('        session_barrier(grid);\n    }\n}', '''        session_barrier(grid);
    }
    for(int i=0;i<8;++i) if(counts[i]) atomicAdd(profile+i,counts[i]);
}''')
    return source


def install_predicate_audit(session):
    if session.rank_mode != 'unsorted' or session.warp_rows:
        raise ValueError('Predicate audit requires the normal unsorted block-row search')
    path = Path(__file__).parent/'backend/basket_session_kernel.cu'
    source = specialize_session_source(bind_trace_tail(audit_source(path.read_text(encoding='utf-8')),session._attempt_capacity),
        session.goods, session.friends)
    session.kernel = session.cp.RawKernel(source, 'basket_session',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
        enable_cooperative_groups=True)
    trace = session.cp.empty((session._attempt_capacity+2, 10), session.cp.float64)
    session.scratch['trace'] = trace
    counts = trace[session._attempt_capacity:].reshape(-1).view(session.cp.uint64)[:16].reshape(2, 8)
    counts.fill(0)
    session.predicate_audit_counts = counts
    session.predicate_audit_sha256 = hashlib.sha256(source.encode()).hexdigest()
    return counts


class PredicateAuditPopulation(ResidentBasketPopulation):
    def __init__(self, engine, **kwargs):
        super().__init__(engine, **kwargs)
        with self.stream:
            install_predicate_audit(self.session)
