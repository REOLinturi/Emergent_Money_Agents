"""Exact frozen-score/live-common bit intersections; computational probe only."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import specialize_session_source


HELPERS = '''
__device__ void refresh_candidate_bits(const Key* raw_keys,const unsigned char* own,
    const unsigned char* accept,unsigned int* masks,int G,int cells,int need) {
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,warps=blockDim.x/32,words=(cells+31)/32;
    for(int word=warp;word<words;word+=warps) {
        const int local=word*32+lane;
        const unsigned int valid=__ballot_sync(0xffffffff,
            local<cells && raw_keys[(long long)need*cells+local]!=INVALID_KEY);
        if(lane==0) masks[need*words+word]=valid;
        if(need==0) {
            const unsigned int common=__ballot_sync(0xffffffff,
                local<cells && own[local%G] && accept[local]);
            if(lane==0) masks[G*words+word]=common;
        }
    }
}
'''


def predicate_bitset_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one predicate-bitset anchor: {old!r}')
        source = source.replace(old, new)

    edit('__device__ void update_common_pairs(', HELPERS+'\n__device__ void update_common_pairs(')
    edit('    unsigned int* common, int G, int F, int need, int offer) {',
        '    unsigned int* common, int G, int F, int need, int offer, unsigned int* common_bits) {')
    edit('''        const bool wanted=own[local%G] && accept[local];
        if(wanted && position==~0u) {''', '''        const bool wanted=own[local%G] && accept[local];
        const unsigned int bit=1u<<(local%32);
        if(wanted) common_bits[local/32]|=bit; else common_bits[local/32]&=~bit;
        if(wanted && position==~0u) {''')
    edit('    const int cells=F*G;', '''    unsigned int* masks=(unsigned int*)(trace+(long long)max_attempts*10);
    const int cells=F*G,words=(cells+31)/32;''')
    edit('        if(tid==0) control[3]=1;', '''        session_barrier(grid);
        for(int need=blockIdx.x;need<G;need+=gridDim.x)
            refresh_candidate_bits(raw_keys,own,accept,masks,G,cells,need);
        if(tid==0) control[3]=1;''')
    old = '''                for(int index=threadIdx.x;index<(int)common[0];index+=blockDim.x) {
                    const int local=common[index+1],f=local/G,offer=local%G;
                    if(!supply[f*G+need] || forbidden[need*G+offer]) continue;
                    const Key key=keys[(long long)need*cells+local];
                    if(key!=INVALID_KEY && key>=frontiers[need]) chosen=min(chosen,key);
                }'''
    edit(old, '''                for(int word=threadIdx.x;word<words;word+=blockDim.x) {
                    unsigned int bits=masks[need*words+word]&masks[G*words+word];
                    while(bits) {
                        const int local=word*32+__ffs(bits)-1,f=local/G,offer=local%G;
                        bits&=bits-1;
                        if(!supply[f*G+need] || forbidden[need*G+offer]) continue;
                        const Key key=keys[(long long)need*cells+local];
                        if(key>=frontiers[need]) chosen=min(chosen,key);
                    }
                }''')
    edit('                update_common_pairs(own,accept,common,G,F,commit.need,commit.offer);',
        '                update_common_pairs(own,accept,common,G,F,commit.need,commit.offer,masks+G*words);')
    return source


def install_predicate_bitsets(session):
    if session.rank_mode != 'unsorted' or session.warp_rows:
        raise ValueError('Predicate bitsets require normal unsorted block rows')
    path = Path(__file__).parent/'backend/basket_session_kernel.cu'
    source = specialize_session_source(bind_trace_tail(predicate_bitset_source(path.read_text(encoding='utf-8')),session._attempt_capacity),
        session.goods, session.friends)
    session.kernel = session.cp.RawKernel(source, 'basket_session',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
        enable_cooperative_groups=True)
    words = (session.goods*session.friends+31)//32
    count = (session.goods+1)*words
    trace = session.cp.empty((session._attempt_capacity+(count*4+79)//80, 10), session.cp.float64)
    session.scratch['trace'] = trace
    session.candidate_bits = trace[session._attempt_capacity:].reshape(-1).view(session.cp.uint32)[:count].reshape(
        session.goods+1, words)
    session.source_hash = hashlib.sha256(source.encode()).hexdigest()
    session.candidate_bitset_bytes = count*4


class PredicateBitsetBasketPopulation(ResidentBasketPopulation):
    def __init__(self, engine, **kwargs):
        super().__init__(engine, **kwargs)
        with self.stream:
            install_predicate_bitsets(self.session)
