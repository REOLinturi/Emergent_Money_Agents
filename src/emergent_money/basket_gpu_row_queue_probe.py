"""Balance independent rows of ONE actor between the unchanged grid barriers."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_occupancy_probe import OccupancyGridSession
from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import specialize_session_source


def row_queue_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one row-queue anchor: {old!r}')
        source = source.replace(old,new)
    edit('    const int cells=F*G;', '''    unsigned int* row_queue=(unsigned int*)(trace+(long long)max_attempts*10);
    const int cells=F*G;''')
    edit('        if(tid==0) control[3]=1;', '        if(tid==0) {*row_queue=0u;control[3]=1;}')
    edit('''        } else for(int need=blockIdx.x;need<G;need+=gridDim.x) {
            if(!dirty[need]) continue;''', '''        } else while(true) {
            __shared__ unsigned int queued_need;
            if(threadIdx.x==0) queued_need=atomicAdd(row_queue,1u);
            __syncthreads();
            const unsigned int need=queued_need;
            // Every lane must copy the claim before the leader can overwrite
            // it in a clean-row continue (which otherwise skips the end barrier).
            __syncthreads();
            if(need>=(unsigned int)G) break;
            if(!dirty[need]) continue;''')
    edit('''        session_barrier(grid);
        // The winner is the smallest score key, then the first need row.''',
        '''        session_barrier(grid);
        // Every row worker is done. The unchanged commit barrier publishes
        // this reset before any worker claims a row of the next iteration.
        if(tid==0) *row_queue=0u;
        // The winner is the smallest score key, then the first need row.''')
    return source


class RowQueueSession(OccupancyGridSession):
    def __init__(self, capture, *, blocks=None, **kwargs):
        if blocks is None:
            import cupy as cp
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
            blocks = min(capture['workspace']['goods'], props['multiProcessorCount'])
        super().__init__(capture,blocks=blocks,**kwargs)
        if self.rank_mode!='unsorted' or self.warp_rows:
            raise ValueError('Row queue requires normal unsorted block rows')
        path=Path(__file__).parent/'backend/basket_session_kernel.cu'
        code=specialize_session_source(bind_trace_tail(row_queue_source(
            path.read_text(encoding='utf-8')),self._attempt_capacity),self.goods,self.friends)
        self.kernel=self.cp.RawKernel(code,'basket_session',
            options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
            enable_cooperative_groups=True)
        trace=self.cp.empty((self._attempt_capacity+1,10),self.cp.float64)
        self.scratch['trace']=trace
        self.row_queue=trace[self._attempt_capacity:].reshape(-1).view(self.cp.uint32)[:1]
        self.source_hash=hashlib.sha256(code.encode()).hexdigest()
        self._validate_occupancy(256)


class RowQueueBasketPopulation(ResidentBasketPopulation):
    session_type=RowQueueSession
