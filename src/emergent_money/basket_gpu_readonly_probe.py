"""Give NVRTC proven read-only non-aliasing inputs, without arithmetic changes."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_occupancy_probe import OccupancyGridSession
from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import specialize_session_source


READONLY = ('roles', 'levels', 'elastic', 'ids', 'raw_tce', 'params')
WRITABLE = ('local', 'sold', 'purchased', 'activity', 'times', 'tce')


def readonly_session_source(source):
    begin = 'extern "C" __global__ void basket_session('
    end = ') {\n    cg::grid_group grid=cg::this_grid();'
    if source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError('Expected one unspecialized session signature')
    start, stop = source.index(begin), source.index(end)
    signature = source[start:stop]
    for declaration in ('const Key* keys', 'const Key* raw_keys', 'const int* roles',
            'const float* levels', 'const float* elastic', 'const int* ids',
            'const float* raw_tce', 'const double* params'):
        if signature.count(declaration) != 1:
            raise ValueError('Expected unqualified frozen input: '+declaration)
        signature = signature.replace(declaration, declaration.replace('* ', '* __restrict__ '))
    return source[:start]+signature+source[stop:]


def validate_readonly_ranges(readonly, writable):
    for name, (address, size) in readonly.items():
        for other, (destination, count) in writable.items():
            if address < destination+count and destination < address+size:
                raise ValueError(f'Frozen input aliases writable storage: {name}/{other}')


class ReadonlyInputSession(OccupancyGridSession):
    def __init__(self, capture, *, blocks=None, **kwargs):
        if blocks is None:
            import cupy as cp
            props = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
            blocks = min(capture['workspace']['goods'], props['multiProcessorCount'])
        super().__init__(capture, blocks=blocks, **kwargs)
        if self.rank_mode != 'unsorted' or self.warp_rows:
            raise ValueError('Read-only probe requires normal unsorted block rows')
        arrays = dict(keys=self.keys, raw_keys=self.search.keys,
            **{name:self.device['transparency' if name=='raw_tce' else name] for name in READONLY})
        writes = {name:self.device[name] for name in WRITABLE}
        writes.update(self.scratch)
        writes['supply_arena'] = self._supply_arena
        # The two key inputs may alias each other: neither is written.
        validate_readonly_ranges({n:(a.data.ptr,a.nbytes) for n,a in arrays.items()},
            {n:(a.data.ptr,a.nbytes) for n,a in writes.items()})
        path = Path(__file__).parent/'backend/basket_session_kernel.cu'
        code = specialize_session_source(readonly_session_source(path.read_text(encoding='utf-8')),
            self.goods, self.friends)
        self.kernel = self.cp.RawKernel(code, 'basket_session',
            options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
            enable_cooperative_groups=True)
        self.source_hash = hashlib.sha256(code.encode()).hexdigest()
        self._validate_occupancy(256)


class ReadonlyInputBasketPopulation(ResidentBasketPopulation):
    session_type = ReadonlyInputSession
