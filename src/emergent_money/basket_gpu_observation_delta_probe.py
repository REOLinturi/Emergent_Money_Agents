"""Exact guarded single-contact observation update, with complete fallback.

No stale demand: only the observation sum is reused, and only when subtraction
and addition have the same exact f64 grid proof as the ordered f32-term sum.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_observation_sum_probe import observation_sum_source
from .basket_gpu_session import specialize_session_source


DELTA_HELPER = r'''
__device__ bool update_observation_delta(double *out,int *metadata,int F,
        float old_sold,float new_sold,float transparency) {
    ObservationRange vr={metadata[0],metadata[1],metadata[2]};
    ObservationRange tr={metadata[3],metadata[4],metadata[5]};
    const double old_value=observation_count(old_sold),value=observation_count(new_sold);
    if(!exact_observation_range(vr,F) || !isfinite(old_value) || old_value<0.) return false;
    include_observation(vr,value);
    if(!exact_observation_range(vr,F)) return false;
    const bool before=old_value>0.,after=value>0.;
    // Commit only increments this event counter. Other changes require a scan.
    if(before && !after) return false;
    if(!before && after) {
        if(!exact_observation_range(tr,F)) return false;
        include_observation(tr,(double)transparency);
        if(!exact_observation_range(tr,F)) return false;
    }
    // The old sum, its subset with one term removed, and the new F-term sum
    // are all exactly representable on the guarded common binary grid.
    out[2]=(out[2]-old_value)+value;
    if(!before && after) {out[1]+=1.;out[3]+=(double)transparency;}
    metadata[0]=vr.minimum;metadata[1]=vr.maximum;metadata[2]=vr.invalid;
    metadata[3]=tr.minimum;metadata[4]=tr.maximum;metadata[5]=tr.invalid;
    return true;
}
'''


def observation_delta_source(source, *, attempt_capacity, audit=False):
    if not isinstance(attempt_capacity, int) or isinstance(attempt_capacity, bool) or attempt_capacity < 1:
        raise ValueError('Delta probe needs allocated attempt capacity')
    source = observation_sum_source(source, 'combined')

    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Unexpected observation-delta anchor: {old!r}')
        source = source.replace(old, new)

    edit('        const int *ids,int F,double *out,int *enabled=nullptr) {',
         '        const int *ids,int F,double *out,int *enabled=nullptr,int *metadata=nullptr) {')
    edit('            if(enabled) {enabled[0]=ve;enabled[1]=te;}', '''
            if(enabled) {enabled[0]=ve;enabled[1]=te;}
            if(metadata) {
                metadata[0]=p.vr.minimum;metadata[1]=p.vr.maximum;metadata[2]=p.vr.invalid;
                metadata[3]=p.tr.minimum;metadata[4]=p.tr.maximum;metadata[5]=p.tr.invalid;
            }''')
    edit('struct Local {', DELTA_HELPER + '\nstruct Local {')
    edit('    int G, F, history;', '    int G, F, history; int* observation_ranges;' +
         (' Key* delta_counts;' if audit else ''))
    edit('        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history};',
         '        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history,\n'
         f'        warp_rows?nullptr:(int*)(trace+(long long){attempt_capacity}*10)' +
         (f', (Key*)(trace+(long long){attempt_capacity}*10)+3*G' if audit else '') + '};')
    edit('                guarded_observation_sum(observed_sold,observed_tce,ids,F,observations+4*need);',
         '                guarded_observation_sum(observed_sold,observed_tce,ids,F,observations+4*need,\n'
         '                    nullptr,s.observation_ranges+6*need);' +
         ('\n                if(threadIdx.x==0) atomicAdd(s.delta_counts+3,1ULL);' if audit else ''))
    edit('    float own_before, peer_need_before, peer_offer_before;',
         '    float own_before, peer_need_before, peer_offer_before, observed_before;')
    edit('                            own_before,peer_need_before,peer_offer_before};',
         '                            own_before,peer_need_before,peer_offer_before,s.sold[f*G+offer]};')
    edit('    if(threadIdx.x==0) s.observation_valid[offer]=0;', '''
    if(threadIdx.x==0) {
        const bool valid=s.observation_ranges && deal!=2 && s.observation_valid[offer];
        const bool updated=valid && update_observation_delta(s.observations+4*offer,
            s.observation_ranges+6*offer,s.F,c.observed_before,s.sold[f*G+offer],s.transparency[f*G+offer]);
        s.observation_valid[offer]=updated;
''' + ('''
        if(deal!=2) {
            atomicAdd(s.delta_counts,1ULL);
            if(valid) atomicAdd(s.delta_counts+1,1ULL);
            if(updated) atomicAdd(s.delta_counts+2,1ULL);
        }
''' if audit else '') + '\n    }')
    return source


class ObservationDeltaBasketPopulation(ActorGraphBasketPopulation):
    """Isolated exact computational candidate; no default/heuristic changes."""
    audit_delta = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        normal = (Path(__file__).parent / 'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code = specialize_session_source(observation_delta_source(normal,
            attempt_capacity=self.session._attempt_capacity, audit=self.audit_delta), self.goods, self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel = self.cp.RawKernel(code, 'basket_session',
                options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
                enable_cooperative_groups=True)
            slots = 3 * self.goods + (4 if self.audit_delta else 0)
            self.session.scratch['trace'] = self.cp.zeros(
                (self.session._attempt_capacity + (slots + 9) // 10, 10), self.cp.float64)
            if self.audit_delta:
                first = self.session._attempt_capacity * 10 + 3 * self.goods
                self.delta_counts = self.session.scratch['trace'].reshape(-1)[first:first+4].view(self.cp.uint64)

class ObservationDeltaAuditPopulation(ObservationDeltaBasketPopulation):
    audit_delta = True
