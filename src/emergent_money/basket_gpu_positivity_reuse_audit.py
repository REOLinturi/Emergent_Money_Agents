"""Observe positive-proof reuse without changing any decision or cache validity."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_need_positivity_probe import need_positivity_source
from .basket_gpu_session import specialize_session_source


NAMES = (
    'row_queries', 'surplus_queries', 'uncached_proof_queries', 'positive_proofs',
    'first_read_sets', 'repeated_read_sets', 'unchanged_read_sets', 'changed_read_sets',
    'positive_reuse_hits', 'reuse_with_changed_inputs', 'invalid_reuse',
    'positive_to_false', 'false_to_positive', 'need_invalidations', 'offer_invalidations',
    'positive_invalidations', 'own_stock_changes', 'own_sales_changes',
    'other_input_changes', 'selected_queries', 'selected_uncached_queries',
    'accepted_trades', 'failed_trades', 'offer_refills',
)
INPUTS = 9
MARKED = re.compile(r'/\* EM_POSITIVITY_REUSE_BEGIN \*/.*?'
                    r'/\* EM_POSITIVITY_REUSE_END \*/\n', re.S)


def audit_slots(goods):
    return len(NAMES) + (INPUTS + 3) * goods


def positivity_reuse_audit_source(normal, *, attempt_capacity):
    if (not isinstance(attempt_capacity, int) or isinstance(attempt_capacity, bool)
            or attempt_capacity < 1):
        raise ValueError('Audit requires allocated attempt capacity')
    source = need_positivity_source(normal, predicate_mode='warp', parallel_selected=True)
    original = source

    def marked(code):
        return '/* EM_POSITIVITY_REUSE_BEGIN */\n' + code + '\n/* EM_POSITIVITY_REUSE_END */\n'

    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Unexpected positivity reuse audit anchor')
        source = source.replace(old, new)

    def after(anchor, code):
        edit(anchor, anchor + marked(code))

    after('    int G, F, history;\n', '    Key* audit;')
    anchor = '        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history};'
    edit(anchor, anchor[:-2] + marked(f', (Key*)(trace+(long long){attempt_capacity}*10)') + '};')
    after('            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;\n', f'''
            for(int field=0;field<3;++field) s.audit[{len(NAMES)}+G*{INPUTS}+field*G+g]=0;
''')
    # One owner per good. Snapshots and the hypothetical bit are diagnostic
    # only; every warp has already evaluated the real fresh certificate.
    after('            __shared__ int start;\n', '            __shared__ int proof_uncached;')
    # Put the diagnostic read before that original call, keeping its tokens.
    anchor = '                max_need=positive?1.:s.maximum_need(need,deal);'
    edit(anchor, marked('                proof_uncached=!target_valid[need];') + anchor)
    after('            if(threadIdx.x==0) {\n                best[need]=chosen;\n', f'''
                Key* counts=s.audit;
                atomicAdd(counts,1ULL);if(deal!=2) atomicAdd(counts+1,1ULL);
                if(deal!=2 && proof_uncached) {{
                    atomicAdd(counts+2,1ULL);if(positive) atomicAdd(counts+3,1ULL);
                    Key* old=counts+{len(NAMES)}+need*{INPUTS};
                    Key* seen=counts+{len(NAMES)}+G*{INPUTS};
                    Key* prior=seen+G;Key* simulated=prior+G;
                    const double inputs[{INPUTS}]={{s.at(STOCK,0,need),s.at(SALES,0,need),
                        s.at(PRODUCTION,0,need),s.effective(0,need),s.at(LIMIT,0,need),
                        s.at(BASE,0,need),levels[0],elastic[need],params[2]}};
                    unsigned int changed=0;
                    for(int i=0;i<{INPUTS};++i) {{
                        const Key bits=(Key)__double_as_longlong(inputs[i]);
                        if(seen[need] && old[i]!=bits) changed|=1u<<i;
                        old[i]=bits;
                    }}
                    if(!seen[need]) atomicAdd(counts+4,1ULL);
                    else {{
                        atomicAdd(counts+5,1ULL);atomicAdd(counts+(changed?7:6),1ULL);
                        if(changed&1u) atomicAdd(counts+16,1ULL);if(changed&2u) atomicAdd(counts+17,1ULL);
                        if(changed&~3u) atomicAdd(counts+18,1ULL);
                        if(prior[need] && !positive) atomicAdd(counts+11,1ULL);
                        if(!prior[need] && positive) atomicAdd(counts+12,1ULL);
                    }}
                    if(simulated[need]) {{
                        atomicAdd(counts+8,1ULL);if(changed) atomicAdd(counts+9,1ULL);
                        if(!positive) atomicAdd(counts+10,1ULL);
                    }}
                    seen[need]=1;prior[need]=positive;
                    // Only positive results are reusable; no negative veto.
                    if(positive) simulated[need]=1;
                }}
''')
    after('        if(g==need || g==offer || s.budget_sensitive[g]) s.target_valid[g]=0;\n', f'''
        if(g==need || g==offer) {{
            atomicAdd(s.audit+(g==need?13:14),1ULL);
            Key* simulated=s.audit+{len(NAMES)}+({INPUTS}+2)*G;
            if(simulated[g]) atomicAdd(s.audit+15,1ULL);
            simulated[g]=0;
        }}
''')
    anchor = '                double maximum=s.maximum_need(need,deal);'
    edit(anchor, marked('''                ++s.audit[19];if(!target_valid[need]) ++s.audit[20];''') + anchor)
    after('                    bool indexes_active=control[0]>0;\n', '''
                    ++s.audit[reason?22:21];
''')
    after('    const bool supply_cross=isfinite(supply_threshold) && c.peer_offer_before<=supply_threshold &&\n'
          '        s.at(STOCK,row,offer)>supply_threshold;\n', '''
    if(threadIdx.x==0 && supply_cross) ++s.audit[23];
''')
    if MARKED.sub('', source) != original:
        raise ValueError('Reuse audit changed executable source')
    return source


def audit_result(values):
    if len(values) != len(NAMES):
        raise ValueError('Invalid proof counter arena')
    result = dict(zip(NAMES, map(int, values)))
    assert result['uncached_proof_queries'] == result['first_read_sets'] + result['repeated_read_sets']
    assert result['repeated_read_sets'] == result['unchanged_read_sets'] + result['changed_read_sets']
    assert result['positive_reuse_hits'] <= result['positive_proofs']
    assert result['invalid_reuse'] == result['reuse_with_changed_inputs'] == 0
    assert result['selected_uncached_queries'] <= result['selected_queries']
    assert result['accepted_trades'] + result['failed_trades'] <= result['selected_queries']
    assert result['need_invalidations'] == result['offer_invalidations'] == result['accepted_trades']
    return result


class PositivityReuseAuditPopulation(ActorGraphBasketPopulation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        normal = (Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code = specialize_session_source(positivity_reuse_audit_source(normal,
            attempt_capacity=self.session._attempt_capacity), self.goods, self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel = self.cp.RawKernel(code, 'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
            size = audit_slots(self.goods)
            self.session.scratch['trace'] = self.cp.zeros(
                (self.session._attempt_capacity+(size+9)//10,10),self.cp.float64)
            first = self.session._attempt_capacity*10
            self.proof_counts = self.session.scratch['trace'].reshape(-1)[
                first:first+len(NAMES)].view(self.cp.uint64)
        self.session.source_hash = self.experimental_session_sha256

    def run_actor_events(self, events, **kwargs):
        if self.session.warp_rows or kwargs.get('warp_rows',False):
            raise ValueError('Proof audit requires block rows')
        return super().run_actor_events(events, **kwargs)

    def certificate_counts(self):
        with self.stream:
            return audit_result(self.cp.asnumpy(self.proof_counts).tolist())
