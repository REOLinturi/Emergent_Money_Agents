"""Fold final row reduction into its leader-only publication and existing barrier."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_occupancy_probe import OccupancyGridSession
from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import specialize_session_source


def row_publish_source(source):
    old = '''            chosen=row_minimum(chosen,reductions);
            if(threadIdx.x==0) {
                best[need]=chosen;
                if(max_need>0.) frontiers[need]=chosen;
                dirty[need]=0;
            }
            __syncthreads();'''
    new = '''            chosen=warp_minimum(chosen);
            if(threadIdx.x%32==0) reductions[threadIdx.x/32]=chosen;
            __syncthreads();
            if(threadIdx.x<32) {
                chosen=threadIdx.x<blockDim.x/32?reductions[threadIdx.x]:INVALID_KEY;
                chosen=warp_minimum(chosen);
                if(threadIdx.x==0) {
                    // Only this leader consumes the final minimum; no shared
                    // broadcast is needed before its existing publication barrier.
                    best[need]=chosen;
                    if(max_need>0.) frontiers[need]=chosen;
                    dirty[need]=0;
                }
            }
            __syncthreads();'''
    if source.count(old) != 1:
        raise ValueError('Expected one final row-publication anchor')
    return source.replace(old, new)


class RowPublishSession(OccupancyGridSession):
    def __init__(self, capture, *, blocks=None, **kwargs):
        if blocks is None:
            import cupy as cp
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
            blocks = min(capture['workspace']['goods'], props['multiProcessorCount'])
        super().__init__(capture, blocks=blocks, **kwargs)
        if self.rank_mode != 'unsorted' or self.warp_rows:
            raise ValueError('Row publication probe requires normal unsorted block rows')
        path = Path(__file__).parent/'backend/basket_session_kernel.cu'
        code = specialize_session_source(row_publish_source(path.read_text(encoding='utf-8')),
            self.goods, self.friends)
        self.kernel = self.cp.RawKernel(code, 'basket_session',
            options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
            enable_cooperative_groups=True)
        self.source_hash = hashlib.sha256(code.encode()).hexdigest()
        self._validate_occupancy(256)


class RowPublishBasketPopulation(ResidentBasketPopulation):
    session_type = RowPublishSession
