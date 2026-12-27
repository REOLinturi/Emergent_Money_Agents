"""Read-only live-target dependency and quantity-cap audit, never a speed trial."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .basket_gpu_observation_sum_probe import CombinedObservationSumPopulation, observation_sum_source
from .basket_gpu_session import specialize_session_source


NAMES = (
    'target_requests', 'target_hits', 'target_computations', 'target_first',
    'target_recomputations', 'all_inputs_unchanged', 'stock_changed', 'need_changed',
    'own_flows_changed', 'observation_inputs_changed', 'other_inputs_changed',
    'same_target_bits', 'changed_target_bits', 'positive_to_zero', 'zero_to_positive',
    'observation_refreshes', 'observation_first', 'same_observation_bits',
    'changed_observation_bits', 'selected_queries', 'selected_misses',
    'quantity_plans', 'target_first_cap_strict', 'target_first_cap_tie',
    'target_final_cap', 'target_final_cap_accepted', 'budget_input_changed',
)
INPUTS = 18
MARKED = re.compile(r'/\* EM_LIVE_REFRESH_AUDIT_BEGIN \*/.*?'
                    r'/\* EM_LIVE_REFRESH_AUDIT_END \*/\n', re.S)


def audit_slots(goods, blocks):
    return 2 * blocks * len(NAMES) + (INPUTS + 6) * goods


def live_refresh_audit_source(source, *, attempt_capacity):
    if not isinstance(attempt_capacity, int) or isinstance(attempt_capacity, bool) or attempt_capacity < 1:
        raise ValueError('Audit needs allocated attempt capacity')
    source = observation_sum_source(source, 'combined')
    original = source

    def marked(code):
        return '/* EM_LIVE_REFRESH_AUDIT_BEGIN */\n' + code + '\n/* EM_LIVE_REFRESH_AUDIT_END */\n'

    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Unexpected live-refresh audit anchor: {old!r}')
        source = source.replace(old, new)

    def before(anchor, code):
        edit(anchor, marked(code) + anchor)

    def after(anchor, code):
        edit(anchor, anchor + marked(code))

    after('    int G, F, history;\n', '    Key* audit;')
    # Counters have a unique single target lane per block. The observer does not
    # change a value, predicate, original store or synchronization operation.
    after('    __device__ double maximum_need(int good, int deal) const {\n', f'''
        Key* counts=audit+((deal==2?0:gridDim.x)+blockIdx.x)*{len(NAMES)};
        ++counts[0]; if(target_valid[good]) ++counts[1];
''')
    before('        double value=compute_maximum_need(good,deal);', f'''
        ++counts[2];
        Key* snapshots=audit+2*gridDim.x*{len(NAMES)};
        Key* seen=snapshots+G*{INPUTS};
        const bool repeat=seen[good]!=0;
        const double prior=repeat?targets[good]:0.;
        int known=0,accepting=0;double volume=0.,tce=0.;
        if(deal!=2) observation(good,known,accepting,volume,tce);
        const Key prior_budget=snapshots[good*{INPUTS}+17];
        snapshots[good*{INPUTS}+17]=0;
        const double inputs[17]={{at(STOCK,0,good),at(NEED,0,good),
            at(SALES,0,good),at(PRODUCTION,0,good),at(PURCHASES,0,good),at(INFLOW,0,good),
            (double)known,(double)accepting,volume,tce,effective(0,good),at(LIMIT,0,good),
            at(BUY,0,good),at(SELL,0,good),at(BASE,0,good),levels[0],elastic[good]}};
        unsigned int changed=0;
        for(int i=0;i<17;++i) {{
            const Key bits=(Key)__double_as_longlong(inputs[i]);
            if(repeat && snapshots[good*{INPUTS}+i]!=bits) changed|=1u<<i;
            snapshots[good*{INPUTS}+i]=bits;
        }}
        seen[good]=1;
''')
    after('                for(int g=0;g<G;++g) budget+=source(g,false);\n', f'''
                audit[2*gridDim.x*{len(NAMES)}+good*{INPUTS}+17]=(Key)__double_as_longlong(budget);
''')
    after('        targets[good]=value; target_valid[good]=1;\n', f'''
        if(!repeat) ++counts[3];
        else {{
            if(prior_budget!=snapshots[good*{INPUTS}+17]) changed|=1u<<17;
            ++counts[4]; if(!changed) ++counts[5];
            if(changed&1u) ++counts[6]; if(changed&2u) ++counts[7];
            if(changed&0x3cu) ++counts[8]; if(changed&0x3c0u) ++counts[9];
            if(changed&0x1fc00u) ++counts[10]; if(changed&(1u<<17)) ++counts[26];
        }}
        if(repeat) {{
            ++counts[(Key)__double_as_longlong(prior)==(Key)__double_as_longlong(value)?11:12];
            if(prior>0. && !(value>0.)) ++counts[13];
            if(!(prior>0.) && value>0.) ++counts[14];
        }}
''')
    # The single extra pointer is diagnostic-only; stripping all marked blocks
    # yields the original source, including the initializer syntax.
    anchor = '        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history};'
    edit(anchor, anchor[:-2] + marked(f', (Key*)(trace+(long long){attempt_capacity}*10)') + '};')
    after('            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;\n', f'''
            Key* seen=s.audit+2*gridDim.x*{len(NAMES)}+G*{INPUTS};
            seen[g]=0;seen[(1+4)*G+g]=0;
''')
    after('                guarded_observation_sum(observed_sold,observed_tce,ids,F,observations+4*need);\n', f'''
                if(threadIdx.x==0) {{
                    Key* counts=s.audit+((deal==2?0:gridDim.x)+blockIdx.x)*{len(NAMES)};
                    Key* seen=s.audit+2*gridDim.x*{len(NAMES)}+G*{INPUTS};
                    Key* old=seen+G;
                    ++counts[15];bool changed=false;
                    for(int i=0;i<4;++i) {{
                        Key bits=(Key)__double_as_longlong(observations[4*need+i]);
                        if(seen[5*G+need] && old[4*need+i]!=bits) changed=true;
                        old[4*need+i]=bits;
                    }}
                    if(!seen[5*G+need]) ++counts[16];
                    else ++counts[changed?18:17];
                    seen[5*G+need]=1;
                }}
''')
    before('                double maximum=s.maximum_need(need,deal);', f'''
                Key* selected_counts=s.audit+(deal==2?0:gridDim.x)*{len(NAMES)};
                ++selected_counts[19];if(!target_valid[need]) ++selected_counts[20];
''')
    after('                    int reason=0;\n', '''
                    ++selected_counts[21];
                    if(maximum<quantity) ++selected_counts[22];
                    if(maximum==quantity) ++selected_counts[23];
                    bool final_target=false;
''')
    edit('                            else {quantity=(double)(float)(quantity-params[7]); if(quantity<params[6]) reason=5;}',
         '                            else {' + marked('final_target=quantity==maximum;') +
         'quantity=(double)(float)(quantity-params[7]); if(quantity<params[6]) reason=5;}')
    before('                    double* event=trace+(long long)control[0]*10;', '''
                    if(final_target) {++selected_counts[24];if(!reason) ++selected_counts[25];}
''')
    if MARKED.sub('', source) != original:
        raise ValueError('Live-refresh audit changed original executable source')
    return source


def audit_result(values, blocks):
    if len(values) != 2 * blocks * len(NAMES):
        raise ValueError('Invalid live-refresh counter arena')
    result = {}
    for stage, offset in (('consumption', 0), ('surplus', blocks * len(NAMES))):
        counts = {name: sum(int(values[offset + b * len(NAMES) + i]) for b in range(blocks))
                  for i, name in enumerate(NAMES)}
        assert counts['target_requests'] == counts['target_hits'] + counts['target_computations']
        assert counts['target_computations'] == counts['target_first'] + counts['target_recomputations']
        assert counts['target_recomputations'] == counts['same_target_bits'] + counts['changed_target_bits']
        assert counts['observation_refreshes'] == (counts['observation_first'] +
            counts['same_observation_bits'] + counts['changed_observation_bits'])
        assert counts['selected_misses'] <= counts['selected_queries']
        assert counts['target_final_cap_accepted'] <= counts['target_final_cap'] <= counts['quantity_plans']
        assert counts['all_inputs_unchanged'] <= counts['target_recomputations']
        result[stage] = counts
    return result


class LiveRefreshAuditPopulation(CombinedObservationSumPopulation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        normal = (Path(__file__).parent / 'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code = specialize_session_source(live_refresh_audit_source(normal,
            attempt_capacity=self.session._attempt_capacity), self.goods, self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel = self.cp.RawKernel(code, 'basket_session',
                options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
                enable_cooperative_groups=True)
            size = audit_slots(self.goods, self.session.blocks)
            self.session.scratch['trace'] = self.cp.zeros(
                (self.session._attempt_capacity + (size + 9) // 10, 10), self.cp.float64)
            first = self.session._attempt_capacity * 10
            self.refresh_counts = self.session.scratch['trace'].reshape(-1)[
                first:first + 2 * self.session.blocks * len(NAMES)].view(self.cp.uint64)

    def run_actor_events(self, events, **kwargs):
        if self.session.warp_rows or kwargs.get('warp_rows', False):
            raise ValueError('Single-lane counters require block rows')
        return super().run_actor_events(events, **kwargs)
