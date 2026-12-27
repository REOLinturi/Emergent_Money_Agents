"""Exact frozen-key rank bins; explicit computational experiment, not default."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import specialize_session_source


META_WORDS = 68
HELPERS = '''
__device__ void build_rank_bins(const Key* raw,Key* payload,unsigned int* meta,
    int cells,Key* reductions) {
    __shared__ unsigned int counts[64],cursors[64];
    Key low=INVALID_KEY,negative_high=INVALID_KEY;
    for(int local=threadIdx.x;local<cells;local+=blockDim.x) {
        const Key key=raw[local];
        if(key==INVALID_KEY) continue;
        const unsigned int high=(unsigned int)(key>>32);
        low=min(low,(Key)high);negative_high=min(negative_high,(Key)(~high));
    }
    const Key minimum=row_minimum(low,reductions);
    const Key maximum_complement=row_minimum(negative_high,reductions);
    if(threadIdx.x==0) {
        const unsigned int lower=minimum==INVALID_KEY?~0u:(unsigned int)minimum;
        const unsigned int upper=maximum_complement==INVALID_KEY?0u:~(unsigned int)maximum_complement;
        const unsigned int difference=minimum==INVALID_KEY?0u:upper-lower;
        const int msb=difference?31-__clz(difference):0;
        meta[65]=lower;meta[66]=msb>5?msb-5:0;meta[67]=0;
    }
    for(int bin=threadIdx.x;bin<64;bin+=blockDim.x) counts[bin]=0;
    __syncthreads();
    for(int local=threadIdx.x;local<cells;local+=blockDim.x) {
        const Key key=raw[local];
        if(key!=INVALID_KEY) {
            const unsigned int bin=((unsigned int)(key>>32)-meta[65])>>meta[66];
            atomicAdd(counts+bin,1u);
        }
    }
    __syncthreads();
    if(threadIdx.x==0) {
        meta[0]=0;
        for(int bin=0;bin<64;++bin) meta[bin+1]=meta[bin]+counts[bin];
    }
    __syncthreads();
    for(int bin=threadIdx.x;bin<64;bin+=blockDim.x) cursors[bin]=meta[bin];
    __syncthreads();
    for(int local=threadIdx.x;local<cells;local+=blockDim.x) {
        const Key key=raw[local];
        if(key!=INVALID_KEY) {
            const unsigned int bin=((unsigned int)(key>>32)-meta[65])>>meta[66];
            payload[atomicAdd(cursors+bin,1u)]=key;
        }
    }
    __syncthreads();
}

__device__ Key rank_bin_minimum(const Key* payload,const unsigned int* meta,
    const unsigned char* own,const unsigned char* supply,const unsigned char* accept,
    const unsigned char* forbidden,int G,int need,Key frontier,Key* reductions) {
    if(frontier==INVALID_KEY || !meta[64]) return INVALID_KEY;
    const unsigned int high=(unsigned int)(frontier>>32);
    const unsigned int first=high<=meta[65]?0u:(high-meta[65])>>meta[66];
    for(unsigned int bin=first;bin<64;++bin) {
        if(meta[bin]==meta[bin+1]) continue;
        Key chosen=INVALID_KEY;
        for(unsigned int index=meta[bin]+threadIdx.x;index<meta[bin+1];index+=blockDim.x) {
            const Key key=payload[index];
            if(key<frontier) continue;
            const int local=(unsigned int)key,f=local/G,offer=local%G;
            if(own[offer] && supply[f*G+need] && accept[local] && !forbidden[need*G+offer])
                chosen=min(chosen,key);
        }
        chosen=row_minimum(chosen,reductions);
        // All later bins have strictly larger high words. Full-key reduction
        // within the complete first eligible bin preserves every slot tie.
        if(chosen!=INVALID_KEY) return chosen;
    }
    return INVALID_KEY;
}
'''


def rank_bins_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one rank-bin anchor: {old!r}')
        source = source.replace(old, new)

    edit('__device__ void refresh_common_pairs(', HELPERS+'\n__device__ void refresh_common_pairs(')
    edit('    const int cells=F*G;', '''    const int cells=F*G;
    unsigned int* rank_meta=(unsigned int*)(trace+(long long)max_attempts*10);
    Key* rank_payload=(Key*)(rank_meta+(long long)G*68);''')
    edit('        if(tid==0) control[3]=1;', '''        session_barrier(grid);
        for(int need=blockIdx.x;need<G;need+=gridDim.x)
            build_rank_bins(raw_keys+(long long)need*cells,rank_payload+(long long)need*cells,
                rank_meta+(long long)need*68,cells,reductions);
        if(tid==0) control[3]=1;''')
    old = '''                for(int index=threadIdx.x;index<(int)common[0];index+=blockDim.x) {
                    const int local=common[index+1],f=local/G,offer=local%G;
                    if(!supply[f*G+need] || forbidden[need*G+offer]) continue;
                    const Key key=keys[(long long)need*cells+local];
                    if(key!=INVALID_KEY && key>=frontiers[need]) chosen=min(chosen,key);
                }'''
    edit(old, '''                chosen=rank_bin_minimum(rank_payload+(long long)need*cells,
                    rank_meta+(long long)need*68,own,supply,accept,forbidden,G,need,
                    frontiers[need],reductions);''')
    return source


def install_rank_bins(session):
    if session.rank_mode != 'unsorted' or session.warp_rows:
        raise ValueError('Rank bins require normal unsorted block rows')
    path = Path(__file__).parent/'backend/basket_session_kernel.cu'
    source = specialize_session_source(bind_trace_tail(rank_bins_source(path.read_text(encoding='utf-8')),
        session._attempt_capacity), session.goods, session.friends)
    session.kernel = session.cp.RawKernel(source, 'basket_session',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
        enable_cooperative_groups=True)
    metadata_bytes = session.goods*META_WORDS*4
    payload_bytes = session.goods*session.goods*session.friends*8
    size = metadata_bytes+payload_bytes
    trace = session.cp.empty((session._attempt_capacity+(size+79)//80,10),session.cp.float64)
    session.scratch['trace'] = trace
    tail = trace[session._attempt_capacity:].reshape(-1)
    session.rank_bin_meta = tail.view(session.cp.uint32)[:session.goods*META_WORDS].reshape(
        session.goods,META_WORDS)
    session.rank_bin_payload = tail.view(session.cp.uint64)[metadata_bytes//8:][:payload_bytes//8].reshape(
        session.goods,session.goods*session.friends)
    session.source_hash = hashlib.sha256(source.encode()).hexdigest()
    session.rank_bin_bytes = size


class RankBinsBasketPopulation(ResidentBasketPopulation):
    def __init__(self, engine, **kwargs):
        super().__init__(engine, **kwargs)
        with self.stream:
            install_rank_bins(self.session)
