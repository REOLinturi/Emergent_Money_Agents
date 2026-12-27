"""Isolated release/acquire publication probe; serial binding order is unchanged."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_occupancy_probe import OccupancyGridSession
from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import specialize_session_source


PUBLICATION_HELPERS = r'''
__device__ unsigned int publication_load(const unsigned int* epoch) {
    unsigned int value;
    asm volatile("ld.acquire.gpu.u32 %0,[%1];" : "=r"(value) : "l"(epoch) : "memory");
    return value;
}
__device__ void publication_store(unsigned int* epoch, unsigned int value) {
    asm volatile("st.release.gpu.u32 [%0],%1;" :: "l"(epoch), "r"(value) : "memory");
}
__device__ void publish_commit(unsigned int* epoch, unsigned int* local_epoch) {
    // Complete every block-0 writer before the leader's device-scope release.
    __syncthreads();
    if(threadIdx.x==0) {
        const unsigned int expected=*local_epoch+1u;
        if(blockIdx.x==0) publication_store(epoch,expected);
        else while(publication_load(epoch)!=expected) {}
        *local_epoch=expected;
    }
    // Propagate the acquire to every reader before the next row search.
    __syncthreads();
}
'''


LITMUS_SOURCE = r'''
#include <cooperative_groups.h>
namespace cg=cooperative_groups;
''' + PUBLICATION_HELPERS + r'''
extern "C" __global__ void publication_litmus(unsigned int* epoch,
    unsigned int* payload, unsigned int* failures, unsigned int iterations) {
    cg::grid_group grid=cg::this_grid();
    __shared__ unsigned int local_epoch;
    if(threadIdx.x==0) local_epoch=publication_load(epoch);
    __syncthreads();
    const unsigned int initial=local_epoch;
    for(unsigned int i=0;i<iterations;++i) {
        // No writer can overwrite the previous publication before all readers.
        for(unsigned int j=threadIdx.x;j<blockDim.x;j+=blockDim.x)
            if(payload[j]!=(initial+i)*1664525u+j) atomicAdd(failures,1u);
        if(gridDim.x==1) __syncthreads(); else grid.sync();
        if(blockIdx.x==0) payload[threadIdx.x]=(initial+i+1u)*1664525u+threadIdx.x;
        publish_commit(epoch,&local_epoch);
    }
    for(unsigned int j=threadIdx.x;j<blockDim.x;j+=blockDim.x)
        if(payload[j]!=(initial+iterations)*1664525u+j) atomicAdd(failures,1u);
}
'''


def publication_epoch_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one publication anchor: {old!r}')
        source = source.replace(old, new)

    edit('__device__ void session_barrier(', PUBLICATION_HELPERS+'\n__device__ void session_barrier(')
    edit('    const int cells=F*G;', '''    unsigned int* epoch=(unsigned int*)(trace+(long long)max_attempts*10);
    __shared__ unsigned int local_epoch;
    const int cells=F*G;''')
    edit('        if(tid==0) control[3]=1;',
        '        if(tid==0) {publication_store(epoch,0u);control[3]=1;}')
    edit('''    session_barrier(grid);
    for(int iteration=0;iteration<chunk && !control[2];++iteration) {''',
        '''    session_barrier(grid);
    if(threadIdx.x==0) local_epoch=publication_load(epoch);
    __syncthreads();
    for(int iteration=0;iteration<chunk && !control[2];++iteration) {''')
    edit('''        session_barrier(grid);
    }
}''', '''        publish_commit(epoch,&local_epoch);
    }
}''')
    return source


class PublicationEpochSession(OccupancyGridSession):
    def __init__(self, capture, *, blocks=None, **kwargs):
        # Keep the normal one-block/SM geometry, but validate actual resources.
        cp_properties = None
        if blocks is None:
            import cupy as cp
            cp_properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
            blocks = min(capture['workspace']['goods'], cp_properties['multiProcessorCount'])
        super().__init__(capture, blocks=blocks, **kwargs)
        props = cp_properties or self.cp.cuda.runtime.getDeviceProperties(self.cp.cuda.runtime.getDevice())
        if props['major'] < 7:
            raise RuntimeError('Publication acquire/release requires SM70 or newer')
        if self.rank_mode != 'unsorted' or self.warp_rows:
            raise ValueError('Publication probe requires normal unsorted block rows')
        path = Path(__file__).parent/'backend/basket_session_kernel.cu'
        code = specialize_session_source(bind_trace_tail(publication_epoch_source(
            path.read_text(encoding='utf-8')), self._attempt_capacity), self.goods, self.friends)
        self.kernel = self.cp.RawKernel(code, 'basket_session',
            options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
            enable_cooperative_groups=True)
        trace = self.cp.empty((self._attempt_capacity+1, 10), self.cp.float64)
        self.scratch['trace'] = trace
        self.publication_epoch = trace[self._attempt_capacity:].reshape(-1).view(self.cp.uint32)[:1]
        self.source_hash = hashlib.sha256(code.encode()).hexdigest()
        self._validate_occupancy(256)


class PublicationEpochBasketPopulation(ResidentBasketPopulation):
    session_type = PublicationEpochSession

    def __init__(self, engine, **kwargs):
        super().__init__(engine, **kwargs)
        self.stats['publication_epoch_bytes'] = 4
        self.stats['publication_allocation_bytes'] = 80
        self.stats['publication_grid_limits'] = dict(self.session._occupancy_limits)
