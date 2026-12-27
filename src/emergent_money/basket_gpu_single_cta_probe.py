"""Isolated one-CTA session scheduling; economic actors remain serial.

Each warp owns disjoint dirty need rows. Its guarded sums have no block-wide
barrier, and all rows finish before the unchanged binding controller runs.
No product, contact, quote, or viable trade is omitted.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation, ActorTurnGraph
from .basket_gpu_observation_sum_probe import SUM_GUARD_HELPERS, PARALLEL_SUM_HELPERS
from .basket_gpu_session import specialize_session_source
from .basket_gpu_warp_probe import compact_warp_source


# Reuse the proven warp reduction, not its block-wide shared staging/barriers.
WARP_PARTIAL_HELPERS = PARALLEL_SUM_HELPERS.split(
    '__device__ void guarded_observation_sum(', 1)[0]

WARP_SUM_HELPER = r'''
__device__ void guarded_warp_observation_sum(const float *sold,
        const float *transparency,const int *ids,int G,int F,int good,
        double *out,int *enabled=nullptr) {
    const int lane=threadIdx.x%32;
    ObservationPartial p=empty_observation_partial();
    for(int f=lane;f<F;f+=32) if(ids[f]>=0) {
        ++p.known;
        double v=observation_count(sold[f*G+good]);
        p.volume+=v;include_observation(p.vr,v);
        if(v>0.) {
            ++p.accepting;double t=(double)transparency[f*G+good];
            p.tce+=t;include_observation(p.tr,t);
        }
    }
    p=warp_observation_partial(p);
    if(lane==0) {
        bool ve=exact_observation_range(p.vr,F),te=exact_observation_range(p.tr,F);
        double volume=p.volume,tce=p.tce;
        // A wide/negative/nonfinite range keeps the exact original slot order.
        if(!ve) {
            volume=0.;for(int f=0;f<F;++f) if(ids[f]>=0)
                volume+=observation_count(sold[f*G+good]);
        }
        if(!te) {
            tce=0.;for(int f=0;f<F;++f) if(ids[f]>=0 &&
                    observation_count(sold[f*G+good])>0.)
                tce+=(double)transparency[f*G+good];
        }
        out[0]=p.known;out[1]=p.accepting;out[2]=volume;out[3]=tce;
        if(enabled) {enabled[0]=ve;enabled[1]=te;}
    }
}
'''


def single_cta_source(source):
    source = compact_warp_source(source)
    anchor = '''                if(!dirty[need]) continue;
                double max_need=lane==0?s.maximum_need(need,deal):0.;'''
    if source.count(anchor) != 1 or source.count('struct Local {') != 1:
        raise ValueError('Unexpected single-CTA observation anchor')
    source = source.replace('struct Local {',
        SUM_GUARD_HELPERS + WARP_PARTIAL_HELPERS + WARP_SUM_HELPER + '\nstruct Local {')
    return source.replace(anchor, '''                if(!dirty[need]) continue;
                if(deal!=2 && !observation_valid[need]) {
                    guarded_warp_observation_sum(sold,raw_tce,ids,G,F,need,observations+4*need);
                    if(lane==0) observation_valid[need]=1;
                    __syncwarp();
                }
                double max_need=lane==0?s.maximum_need(need,deal):0.;''')


class SingleCtaLaunch:
    """Explicit wide session launch, without broadening normal validation."""

    def __init__(self, kernel, threads):
        self._kernel, self.actual_threads = kernel, threads

    @property
    def kernel(self):
        return self._kernel.kernel

    @property
    def attributes(self):
        return self._kernel.attributes

    def compile(self):
        return self._kernel.compile()

    def __call__(self, grid, block, args):
        if grid != (1,) or block != (256,):
            raise ValueError('Wide single-CTA controller requires logical 256 threads and one block')
        return self._kernel(grid, (self.actual_threads,), args)


class SingleCtaTurnGraph(ActorTurnGraph):
    def add_kernel(self, graph, kernel, arguments, blocks, threads, dependencies=()):
        if isinstance(kernel, SingleCtaLaunch):
            if blocks != 1 or threads != 256:
                raise ValueError('Wide single-CTA graph requires logical 256 threads and one block')
            threads = kernel.actual_threads
        return super().add_kernel(graph, kernel, arguments, blocks, threads, dependencies)


class SingleCtaBasketPopulation(ActorGraphBasketPopulation):
    """Explicit experimental dispatch only, using the normal bounded widths."""

    graph_type = SingleCtaTurnGraph

    def __init__(self, *args, blocks=1, single_cta_threads=256, **kwargs):
        if isinstance(blocks, bool) or not isinstance(blocks, int) or blocks != 1:
            raise ValueError('Single-CTA probe requires exactly one block')
        if (isinstance(single_cta_threads, bool) or not isinstance(single_cta_threads, int)
                or single_cta_threads not in (256, 512)):
            raise ValueError('Single-CTA width must be 256 or 512')
        if kwargs.get('rank_mode', 'unsorted') != 'unsorted' or kwargs.get('warp_rows', False):
            raise ValueError('Single-CTA probe requires the normal unsorted source layout')
        super().__init__(*args, blocks=1, **kwargs)
        source = (Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code = specialize_session_source(single_cta_source(source), self.goods, self.friends)
        if single_cta_threads == 512:
            anchor = 'extern "C" __global__ void basket_session('
            if code.count(anchor) != 1:
                raise ValueError('Unexpected single-CTA launch-bounds anchor')
            code = code.replace(anchor,
                'extern "C" __global__ __launch_bounds__(512) void basket_session(')
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            kernel = self.cp.RawKernel(code, 'basket_session',
                options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
                enable_cooperative_groups=True)
            kernel.compile()
            resident_blocks = int(self.cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                kernel.kernel.ptr, single_cta_threads, 0))
            if (kernel.attributes['max_threads_per_block'] < single_cta_threads or
                    resident_blocks < 1):
                raise ValueError('Single-CTA kernel cannot reside at the bounded maximum width')
            self.session.kernel = (kernel if single_cta_threads == 256 else
                SingleCtaLaunch(kernel, single_cta_threads))
        self.single_cta_threads = single_cta_threads
        self.session.source_hash = self.experimental_session_sha256
        self.session.warp_rows = True
        self.stats['single_cta_rows'] = True
        self.stats['single_cta_block_limit'] = 1
        self.stats['single_cta_actual_threads'] = single_cta_threads
        self.stats['single_cta_actual_active_blocks_per_sm'] = resident_blocks

    def run_actor_events(self, events, *, attempt_chunk=128, threads=256, profile_actors=()):
        if self.single_cta_threads == 512 and (isinstance(threads, bool) or threads != 256):
            raise ValueError('Wide single-CTA controller requires logical 256 threads')
        return super().run_actor_events(events, attempt_chunk=attempt_chunk,
            threads=threads, profile_actors=profile_actors)


class SingleCta512BasketPopulation(SingleCtaBasketPopulation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, single_cta_threads=512, **kwargs)
