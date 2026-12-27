"""Exact positivity certificate, not stale/capped/approximate demand.

Row ranking consumes only maximum_need > 0. A local base-stock lower bound
can prove that predicate without evaluating observational reserve extensions.
The binding controller still evaluates the real maximum, quantity and trace.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_observation_sum_probe import observation_sum_source
from .basket_gpu_session import specialize_session_source
from .basket_gpu_single_cta_probe import WARP_SUM_HELPER


POSITIVITY_METHOD = r'''
    __device__ bool certified_base_need(int good,int deal) const {
        if(deal==2 || target_valid[good]) return false;
        const double current=effective(0,good),stock=at(STOCK,0,good),base=at(LIMIT,0,good);
        if(!isfinite(current) || !isfinite(stock) || !isfinite(base) ||
                current<0. || stock<0. || base<0. || !(stock<base-current)) return false;
        const bool legacy=at(SALES,0,good)>__fsub_rn(at(PRODUCTION,0,good),(float)current);
        const double aspiration=params[2]>EPS ? fmax(fmin(current*params[2],base),0.) : 0.;
        // The full target is >= base. The same eligibility gate is satisfied,
        // and stock < base-current proves that its return value is positive.
        // Only stock/sales/production/current/base affect this proof; the
        // original need/offer invalidations cover changes within the session.
        return legacy || (aspiration>EPS && stock<aspiration-EPS);
    }
'''


def need_positivity_source(source, *, predicate_mode='replicated', cache_observations=False,
                          parallel_selected=False, audit=False, attempt_capacity=None):
    if predicate_mode not in ('replicated','warp','leader'):
        raise ValueError('Unknown positivity predicate scheduling mode')
    if not isinstance(cache_observations, bool) or not isinstance(parallel_selected, bool):
        raise ValueError('Observation memoization must be bool')
    source = observation_sum_source(source, 'combined')

    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Unexpected need-positivity source anchor')
        source = source.replace(old, new)

    edit('    __device__ double maximum_need(int good, int deal) const {',
        POSITIVITY_METHOD + '\n    __device__ double maximum_need(int good, int deal) const {')
    if parallel_selected:
        edit('struct Local {', WARP_SUM_HELPER + '\nstruct Local {')
        edit('''                if(threadIdx.x==0) reductions[0]=winner;
            }
        }
        if(tid==0) {''', '''                winner=__shfl_sync(0xffffffff,winner,0);
                const int selected=winner==INVALID_KEY?-1:(int)(unsigned int)winner;
                // All lanes of the winner warp have the same canonical row.
                // Warm a deferred observation with this warp, not a scalar
                // contact loop or an extra collective across idle grid blocks.
                if(deal!=2 && selected>=0 && !target_valid[selected] && !observation_valid[selected]) {
                    guarded_warp_observation_sum(sold,raw_tce,ids,G,F,selected,observations+4*selected);
                    if(threadIdx.x==0) observation_valid[selected]=1;
                    __syncwarp();
                }
                if(threadIdx.x==0) reductions[0]=winner;
            }
        }
        if(tid==0) {''')
    if cache_observations:
        # The same ordered fallback cache already proven in compact_warp_source.
        # Observe each full current contact scan once, not on every selected
        # target miss. Original offer invalidation still applies after commits.
        edit('''            if(v>0.) {++accepting; tce+=transparency[f*G+good];}
        }
    }
    __device__ double source''', '''            if(v>0.) {++accepting; tce+=transparency[f*G+good];}
        }
        observations[4*good]=known;observations[4*good+1]=accepting;
        observations[4*good+2]=volume;observations[4*good+3]=tce;
        observation_valid[good]=1;
    }
    __device__ double source''')
    predicate = {
        'replicated': '            const bool positive=s.certified_base_need(need,deal);\n',
        'warp': '''            int positive=threadIdx.x%32==0?s.certified_base_need(need,deal):0;
            positive=__shfl_sync(0xffffffff,positive,0);
''',
        'leader': '''            __shared__ int positive;
            if(threadIdx.x==0) positive=s.certified_base_need(need,deal);
            __syncthreads();
'''}[predicate_mode]
    edit('            if(deal!=2 && !observation_valid[need]) {', predicate +
        '            if(deal!=2 && !observation_valid[need] && !positive) {')
    edit('                max_need=s.maximum_need(need,deal); start=0;',
        ('                const bool uncached=!target_valid[need];\n' if audit else '') +
        '                max_need=positive?1.:s.maximum_need(need,deal); start=0;' + ('''
                Key* counts=(Key*)(trace+(long long)ALLOCATED_ATTEMPTS*10);
                atomicAdd(counts,1ULL);
                if(deal!=2) atomicAdd(counts+1,1ULL);
                if(positive) atomicAdd(counts+2,1ULL);
                if(!positive && uncached) atomicAdd(counts+3,1ULL);
''' if audit else ''))
    if audit:
        if (not isinstance(attempt_capacity, int) or isinstance(attempt_capacity, bool)
                or attempt_capacity < 1):
            raise ValueError('Positivity audit requires allocated trace capacity')
        source = source.replace('ALLOCATED_ATTEMPTS', str(attempt_capacity))
        edit('                double maximum=s.maximum_need(need,deal);', '''
                Key* counts=(Key*)(trace+(long long)''' + str(attempt_capacity) + '''*10);
                atomicAdd(counts+4,1ULL);
                if(!s.target_valid[need]) atomicAdd(counts+5,1ULL);
                double maximum=s.maximum_need(need,deal);''')
    return source


class NeedPositivityBasketPopulation(ActorGraphBasketPopulation):
    audit_positivity = False

    def __init__(self, *args, predicate_mode='replicated', cache_observations=False,
                 parallel_selected=False, **kwargs):
        if predicate_mode not in ('replicated','warp','leader'):
            raise ValueError('Unknown positivity predicate scheduling mode')
        if not isinstance(cache_observations, bool) or not isinstance(parallel_selected, bool):
            raise ValueError('Observation memoization must be bool')
        super().__init__(*args, **kwargs)
        normal = (Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code = specialize_session_source(need_positivity_source(normal,
            predicate_mode=predicate_mode, cache_observations=cache_observations,
            parallel_selected=parallel_selected,
            audit=self.audit_positivity,
            attempt_capacity=self.session._attempt_capacity),
            self.goods, self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel = self.cp.RawKernel(code, 'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
            if self.audit_positivity:
                self.session.scratch['trace'] = self.cp.zeros(
                    (self.session._attempt_capacity+1, 10), self.cp.float64)
        self.session.source_hash = self.experimental_session_sha256
        self.stats['need_positivity_predicate_mode'] = predicate_mode
        self.stats['need_positivity_cache_observations'] = cache_observations
        self.stats['need_positivity_parallel_selected'] = parallel_selected


class NeedPositivityAuditPopulation(NeedPositivityBasketPopulation):
    audit_positivity = True

    def certificate_counts(self):
        with self.stream:
            tail = self.session.scratch['trace'][self.session._attempt_capacity].view(self.cp.uint64)
            return self.cp.asnumpy(tail[:6]).tolist()
