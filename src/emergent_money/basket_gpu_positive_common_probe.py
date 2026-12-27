"""Exact positive-score common lists; explicit computational trial only."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import specialize_session_source


HELPERS = '''
__device__ void refresh_positive_common(const Key* raw_keys,const unsigned char* own,
    const unsigned char* accept,unsigned int* list,int G,int cells,int need) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,warps=blockDim.x/32;
    unsigned int* inverse=list+1+cells;
    if(threadIdx.x==0) list[0]=0;
    for(int local=threadIdx.x;local<cells;local+=blockDim.x) inverse[local]=~0u;
    __syncthreads();
    for(int word=warp;word<(cells+31)/32;word+=warps) {
        const int local=word*32+lane;
        const bool eligible=local<cells && raw_keys[(long long)need*cells+local]!=INVALID_KEY &&
            own[local%G] && accept[local];
        const unsigned int bits=__ballot_sync(0xffffffff,eligible);
        if(!bits) continue;
        unsigned int start=lane==0?atomicAdd(list,__popc(bits)):0;
        start=__shfl_sync(0xffffffff,start,0);
        if(eligible) {
            const unsigned int index=start+__popc(bits&((1u<<lane)-1u));
            list[1+index]=local;inverse[local]=index;
        }
    }
}
'''


def positive_common_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one positive-common anchor: {old!r}')
        source = source.replace(old, new)

    edit('__device__ void update_common_pairs(', HELPERS+'\n__device__ void update_common_pairs(')
    edit('    unsigned int* common, int G, int F, int need, int offer) {',
        '    unsigned int* common, int G, int F, int need, int offer, const Key* raw_keys, unsigned int* positive) {')
    edit('''            common[1+position]=last;inverse[last]=position;inverse[local]=~0u;
        }
    }
}

extern "C" __global__ void basket_session(''', '''            common[1+position]=last;inverse[last]=position;inverse[local]=~0u;
        }
    }
    __syncthreads();
    // One writer per need list. Changes contains exactly the common-membership
    // delta, including replenished offers; scores are frozen for this session.
    const int cells=G*F;
    for(int row=threadIdx.x;row<G;row+=blockDim.x) {
        unsigned int* list=positive+(long long)row*(1+2*cells);
        unsigned int* back=list+1+cells;
        for(unsigned int c=0;c<changes[0];++c) {
            const unsigned int local=changes[1+c];
            if(raw_keys[(long long)row*cells+local]==INVALID_KEY) continue;
            const unsigned int position=back[local];
            const bool wanted=own[local%G] && accept[local];
            if(wanted && position==~0u) {
                const unsigned int index=list[0]++;
                list[1+index]=local;back[local]=index;
            } else if(!wanted && position!=~0u) {
                const unsigned int last=list[--list[0]+1];
                list[1+position]=last;back[last]=position;back[local]=~0u;
            }
        }
    }
}

extern "C" __global__ void basket_session(''')
    edit('    const int cells=F*G;', '''    unsigned int* positive=(unsigned int*)(trace+(long long)max_attempts*10);
    const int cells=F*G;''')
    edit('        if(tid==0) control[3]=1;', '''        session_barrier(grid);
        for(int need=blockIdx.x;need<G;need+=gridDim.x)
            refresh_positive_common(raw_keys,own,accept,positive+(long long)need*(1+2*cells),G,cells,need);
        if(tid==0) control[3]=1;''')
    old = '''                for(int index=threadIdx.x;index<(int)common[0];index+=blockDim.x) {
                    const int local=common[index+1],f=local/G,offer=local%G;'''
    edit(old, '''                const unsigned int* list=positive+(long long)need*(1+2*cells);
                for(int index=threadIdx.x;index<(int)list[0];index+=blockDim.x) {
                    const int local=list[index+1],f=local/G,offer=local%G;''')
    edit('                update_common_pairs(own,accept,common,G,F,commit.need,commit.offer);',
        '                update_common_pairs(own,accept,common,G,F,commit.need,commit.offer,raw_keys,positive);')
    return source


def install_positive_common(session):
    if session.rank_mode != 'unsorted' or session.warp_rows:
        raise ValueError('Positive common lists require normal unsorted block rows')
    path = Path(__file__).parent/'backend/basket_session_kernel.cu'
    source = specialize_session_source(bind_trace_tail(positive_common_source(path.read_text(encoding='utf-8')),session._attempt_capacity),
        session.goods, session.friends)
    session.kernel = session.cp.RawKernel(source, 'basket_session',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
        enable_cooperative_groups=True)
    count = session.goods*(1+2*session.goods*session.friends)
    trace = session.cp.empty((session._attempt_capacity+(count*4+79)//80, 10), session.cp.float64)
    session.scratch['trace'] = trace
    session.positive_common = trace[session._attempt_capacity:].reshape(-1).view(session.cp.uint32)[:count].reshape(
        session.goods, 1+2*session.goods*session.friends)
    session.source_hash = hashlib.sha256(source.encode()).hexdigest()
    session.positive_common_bytes = count*4


class PositiveCommonBasketPopulation(ResidentBasketPopulation):
    def __init__(self, engine, **kwargs):
        super().__init__(engine, **kwargs)
        with self.stream:
            install_positive_common(self.session)
