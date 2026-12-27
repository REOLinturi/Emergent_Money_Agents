"""Exact, actor-scoped score reuse; never selected by production CLI dispatch."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .basket_gpu_actor_graph_probe import (ActorGraphBasketPopulation, ActorTurnGraph,
    KERNEL_SIGNATURE, device_index_source)


REUSE_SOURCE = r'''
#include <cuda_runtime.h>
// The full quote vectors are compared as bits, including signed zero and NaN.
extern "C" __global__ void remember_quotes(const float *packed, float *saved,
        const unsigned int *invalid, int *metadata, unsigned long long *counts,
        const int *turn, int size) {
    if (turn[2]) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<size) saved[i]=packed[i];
    if (i==0) {
        metadata[0]=turn[0]; metadata[1]=!*invalid;
        ++counts[0];
    }
}
extern "C" __global__ void reset_comparison(unsigned int *changed,
        const int *metadata, const int *turn, unsigned int *invalid) {
    *changed=turn[2] || !metadata[1] || metadata[0]!=turn[0];
    if (!turn[2]) *invalid=0;
}
extern "C" __global__ void compare_quotes(const float *packed, const float *saved,
        unsigned int *changed, const int *turn, int size) {
    if (turn[2]) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<size && __float_as_uint(packed[i])!=__float_as_uint(saved[i]))
        atomicOr(changed,1u);
}
extern "C" __global__ void begin_rescore(const unsigned int *changed,
        const int *turn, unsigned long long *counts, cudaGraphConditionalHandle handle) {
    if (!turn[2] && !*changed) ++counts[2];
    cudaGraphSetConditional(handle, !turn[2] && *changed);
}
extern "C" __global__ void end_rescore(const int *turn,
        unsigned long long *counts, cudaGraphConditionalHandle handle) {
    if (!turn[2]) ++counts[1];
    cudaGraphSetConditional(handle,0);
}
'''


class ScoreReuseTurnGraph(ActorTurnGraph):
    """Only immutable raw score keys survive between this actor's sessions.

    Live quantities/contact IDs are gathered anew; the ordinary score control
    reset still invalidates every quantity, rejection, frontier and target cache.
    """

    def enqueue_scores(self, packed, deal):
        if deal == 2:
            self.saved_quotes = self.cp.empty_like(packed)
            self.quote_metadata = self.cp.zeros(2, self.cp.int32)
            self.quote_changed = self.cp.zeros(1, self.cp.uint32)
            # Diagnostic counters stay on device until an explicit observer read.
            self.score_counts = self.cp.zeros(3, self.cp.uint64)
            self.reuse_module = self.cp.RawModule(code=REUSE_SOURCE, options=('--std=c++17',),
                enable_cooperative_groups=True)
            self.source_hashes['score_reuse_helpers'] = hashlib.sha256(REUSE_SOURCE.encode()).hexdigest()
            self.reuse_kernels = {name: self.reuse_module.get_function(name) for name in
                ('remember_quotes', 'reset_comparison', 'compare_quotes', 'begin_rescore', 'end_rescore')}
            super().enqueue_scores(packed, deal)
            self.enqueue(self.reuse_kernels['remember_quotes'], (packed, self.saved_quotes,
                self.owner.session.search._invalid, self.quote_metadata, self.score_counts,
                self.turn, np.int32(packed.size)), (packed.size+255)//256, 256)
            return
        if deal != 1:
            raise ValueError('Score reuse requires a consumption/surplus session pair')
        o, gpu = self.owner, self.owner.session
        self.enqueue(self.reuse_kernels['reset_comparison'],
            (self.quote_changed, self.quote_metadata, self.turn, gpu.search._invalid), 1, 1)
        self.enqueue(self.reuse_kernels['compare_quotes'],
            (packed, self.saved_quotes, self.quote_changed, self.turn, np.int32(packed.size)),
            (packed.size+255)//256, 256)
        self.enqueue_rescore(packed)
        # Even on a hit, force initialization of all dynamic session caches.
        self.enqueue(self.kernels['wave_score_control'],
            (gpu.search._invalid, gpu.scratch['control'], self.turn), 1, 1)

    def enqueue_rescore(self, packed):
        o, gpu = self.owner, self.owner.session
        handle = self.handle()
        helper_args = (self.turn, self.score_counts, handle)
        self.enqueue(self.reuse_kernels['begin_rescore'],
            (self.quote_changed, *helper_args), 1, 1)
        node, body = self.condition(self.body, handle, self.tail)
        compute = self.add_kernel(body, self.kernels['wave_score_keys'],
            (packed, gpu.search.keys, gpu.search._invalid, np.int32(o.goods), np.int32(o.friends),
                np.int64(0), np.int64(o.goods), self.turn), (gpu.search.keys.size+255)//256, 256)
        self.add_kernel(body, self.reuse_kernels['end_rescore'], helper_args, 1, 1, [compute])
        self.tail = [node]


class ScoreReuseBasketPopulation(ActorGraphBasketPopulation):
    graph_type = ScoreReuseTurnGraph


GUARDED_PRELUDE = '''
    if (blockIdx.x==0 && threadIdx.x==0) ++counts[*changed ? 1 : 2];
    if (!*changed) return;'''


def guarded_score_source(source):
    """Keep the complete scorer body literal, adding only a cache-hit guard."""
    code, _ = device_index_source(source, actor_required=False)
    def replace(match):
        if match.group(1) != 'wave_score_keys':
            return match.group(0)
        return ('extern "C" __global__ void reusable_wave_score_keys('
            + match.group(2) + ', const unsigned int *changed, unsigned long long *counts) {')
    code, count = KERNEL_SIGNATURE.subn(replace, code)
    if count != 2 or code.count('reusable_wave_score_keys(') != 1:
        raise ValueError('Unexpected guarded scorer signatures')
    marker = '\n    if (turn[2]) return;'
    return code.replace(marker, marker+GUARDED_PRELUDE, 1)


class GuardedScoreReuseTurnGraph(ScoreReuseTurnGraph):
    """Avoid an additional conditional node; a hit exits the scorer immediately."""

    def enqueue_rescore(self, packed):
        o, gpu = self.owner, self.owner.session
        source = (Path(__file__).parent/'backend/wave_score_kernel.cu').read_text(encoding='utf-8')
        code = guarded_score_source(source)
        self.source_hashes['guarded_wave_score_keys'] = hashlib.sha256(code.encode()).hexdigest()
        self.guarded_module = self.cp.RawModule(code=code,
            options=('--fmad=false','--ftz=false','--prec-div=true'))
        self.enqueue(self.guarded_module.get_function('reusable_wave_score_keys'),
            (packed,gpu.search.keys,gpu.search._invalid,np.int32(o.goods),np.int32(o.friends),
                np.int64(0),np.int64(o.goods),self.turn,self.quote_changed,self.score_counts),
            (gpu.search.keys.size+255)//256,256)


class GuardedScoreReuseBasketPopulation(ScoreReuseBasketPopulation):
    graph_type = GuardedScoreReuseTurnGraph
