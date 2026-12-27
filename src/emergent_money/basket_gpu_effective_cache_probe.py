"""Memoize session-invariant effective needs; no consumption/target rule changes."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_occupancy_probe import OccupancyGridSession
from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import specialize_session_source


def effective_cache_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one effective-cache anchor: {old!r}')
        source = source.replace(old, new)
    edit('    int G, F, history;', '    int G, F, history;\n    const float* frozen_effective;')
    edit('''    __device__ float effective(int row, int good) const {
        return __fadd_rn(at(BASE,row,good), __fmul_rn(fmaxf(__fsub_rn(levels[row],1.f),0.f),elastic[good]));
    }''', '''    __device__ float compute_effective(int row, int good) const {
        return __fadd_rn(at(BASE,row,good), __fmul_rn(fmaxf(__fsub_rn(levels[row],1.f),0.f),elastic[good]));
    }
    __device__ float effective(int row, int good) const {
        return frozen_effective[row*G+good];
    }''')
    edit('    const int cells=F*G;', '''    float* frozen_effective=(float*)(trace+(long long)max_attempts*10);
    const int cells=F*G;''')
    edit('        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history};',
        '        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history,frozen_effective};')
    edit('''    if(!control[3]) {
        for(int g=tid;g<G;g+=stride) {''', '''    if(!control[3]) {
        for(int i=tid;i<(F+1)*G;i+=stride)
            frozen_effective[i]=s.compute_effective(i/G,i%G);
        for(int g=tid;g<G;g+=stride) {''')
    edit('''        for(int g=tid;g<G;g+=stride) {
            own[g]=s.at(STOCK,0,g)>__fadd_rn(s.effective(0,g),1.f);''',
        '''        for(int g=tid;g<G;g+=stride) {
            own[g]=s.at(STOCK,0,g)>__fadd_rn(s.compute_effective(0,g),1.f);''')
    # The existing first grid barrier publishes the cache before any reader.
    return source


class EffectiveCacheSession(OccupancyGridSession):
    def __init__(self, capture, *, blocks=None, **kwargs):
        if blocks is None:
            import cupy as cp
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
            blocks = min(capture['workspace']['goods'], props['multiProcessorCount'])
        super().__init__(capture, blocks=blocks, **kwargs)
        if self.rank_mode != 'unsorted' or self.warp_rows:
            raise ValueError('Effective cache requires normal unsorted block rows')
        path = Path(__file__).parent/'backend/basket_session_kernel.cu'
        code = specialize_session_source(bind_trace_tail(effective_cache_source(
            path.read_text(encoding='utf-8')), self._attempt_capacity), self.goods, self.friends)
        self.kernel = self.cp.RawKernel(code, 'basket_session',
            options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
            enable_cooperative_groups=True)
        count = (self.friends+1)*self.goods
        trace = self.cp.empty((self._attempt_capacity+(count*4+79)//80, 10), self.cp.float64)
        self.scratch['trace'] = trace
        self.frozen_effective = trace[self._attempt_capacity:].reshape(-1).view(self.cp.float32)[:count].reshape(
            self.friends+1, self.goods)
        self.effective_cache_bytes = count*4
        self.source_hash = hashlib.sha256(code.encode()).hexdigest()
        self._validate_occupancy(256)


class EffectiveCacheBasketPopulation(ResidentBasketPopulation):
    session_type = EffectiveCacheSession
