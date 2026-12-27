"""Read-only CUDA ranking provider for isolated A/B wave experiments."""
from __future__ import annotations

import os
import hashlib
import time
from pathlib import Path

import numpy as np


def validate_packed(packed, agents, goods, friends):
    array = np.asarray(packed)
    if agents < 0 or goods <= 0 or friends <= 0 or goods * friends >= 2**32:
        raise ValueError('Invalid wave score dimensions')
    if array.dtype != np.float32 or not array.flags.c_contiguous:
        raise ValueError('Packed score inputs must be contiguous float32')
    if array.size != agents * (3 + 5 * friends) * goods or not np.all(np.isfinite(array)):
        raise ValueError('Invalid or nonfinite packed score inputs')
    return array.reshape(agents, 3 + 5 * friends, goods)


def numpy_rankings(packed, agents, goods, friends):
    """Independent arithmetic/provider contract oracle; not a fast backend."""
    array = validate_packed(packed, agents, goods, friends)
    offsets, keys = [0], []
    local = np.arange(friends * goods, dtype=np.uint64)
    for own in array:
        peer = own[3:].reshape(friends, 5, goods)
        for need in range(goods):
            present = peer[:, 2, need] != 0
            active = peer[present]
            score = np.zeros((friends, goods), np.float32)
            with np.errstate(over='ignore', invalid='ignore'):
                values = (active[:, 0] / np.maximum(active[:, 1, need, None], np.float32(1e-6)))
                values = values * active[:, 3, need, None]
                values = values - own[1] / np.maximum(own[0, need] * active[:, 4], np.float32(1e-6))
                values = values * own[2]
                values = values * active[:, 2, need, None]
                if own[2, need] == 12:
                    values = values / np.float32(2)
            score[present] = values
            score[:, need] = 0
            if np.any(np.isnan(score)):
                raise FloatingPointError('NaN score: cannot preserve Rust partial-order semantics')
            score = score.reshape(-1)
            positive = score > 0
            bits = score.view(np.uint32)
            row = ((~bits[positive]).astype(np.uint64) << np.uint64(32)) | local[positive]
            row.sort()
            keys.append(row)
            offsets.append(offsets[-1] + row.size)
    return np.array(offsets, dtype=np.uint64), np.concatenate(keys) if keys else np.empty(0, np.uint64)


class GpuWaveScorer:
    """Exhaustive tiled scoring and full ranking; no top-k/candidate pruning."""

    def __init__(self, max_tile_cells=8_000_000, profile=True):
        if max_tile_cells <= 0:
            raise ValueError('Positive tile budget required')
        os.environ.setdefault('CUPY_CACHE_DIR', str(Path(__file__).resolve().parents[2] / 'tmp/wave_gpu_cache'))
        Path(os.environ['CUPY_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError('CUDA device is unavailable')
        self.cp = cp
        self.max_tile_cells = max_tile_cells
        self.profile = profile
        source = (Path(__file__).parent / 'backend/wave_score_kernel.cu').read_text(encoding='utf-8')
        self.kernel = cp.RawKernel(source, 'wave_score_keys',
            options=('--fmad=false', '--ftz=false', '--prec-div=true'))
        self.metadata = dict(cupy_version=cp.__version__, runtime_version=cp.cuda.runtime.runtimeGetVersion(),
            driver_version=cp.cuda.runtime.driverGetVersion(), max_tile_cells=max_tile_cells,
            ranking='full segmented score/local key sort',
            kernel_sha256=hashlib.sha256(source.encode()).hexdigest())
        self.stats = dict(calls=0, tiles=0, input_bytes=0, returned_bytes=0, peak_tile_cells=0,
            provider_seconds=0.0, input_transfer_seconds=0.0, kernel_seconds=0.0,
            sort_seconds=0.0, compact_seconds=0.0, output_transfer_seconds=0.0)

    def __call__(self, packed, agents, goods, friends):
        started = time.perf_counter()
        array = validate_packed(packed, agents, goods, friends)
        cp = self.cp
        if agents == 0:
            return np.array([0], np.uint64), np.empty(0, np.uint64)
        cells = friends * goods
        if cells > self.max_tile_cells:
            raise ValueError('One full opportunity row exceeds tile budget; raise the budget explicitly')
        rows_per_tile = max(1, self.max_tile_cells // cells)
        stamps = []

        def stamp():
            if not self.profile:
                return None
            event = cp.cuda.Event()
            event.record()
            return event

        before_input = stamp()
        device = cp.asarray(array)
        after_input = stamp()
        invalid = cp.zeros(1, dtype=cp.uint32)
        offsets, pieces = [0], []
        for first in range(0, agents * goods, rows_per_tile):
            rows = min(rows_per_tile, agents * goods - first)
            keys = cp.empty((rows, cells), dtype=cp.uint64)
            before_kernel = stamp()
            self.kernel(((rows * cells + 255) // 256,), (256,),
                (device, keys, invalid, np.int32(goods), np.int32(friends), np.int64(first), np.int64(rows)))
            after_kernel = stamp()
            keys.sort(axis=-1)
            after_sort = stamp()
            positive = keys != cp.uint64(2**64 - 1)
            counts = cp.sum(positive, axis=1, dtype=cp.uint64)
            compact = keys[positive]
            after_compact = stamp()
            host_counts = cp.asnumpy(counts)
            host_keys = cp.asnumpy(compact)
            after_output = stamp()
            offsets.extend((np.cumsum(host_counts, dtype=np.uint64) + offsets[-1]).tolist())
            pieces.append(host_keys)
            stamps.append((before_kernel, after_kernel, after_sort, after_compact, after_output))
            self.stats['tiles'] += 1
            self.stats['peak_tile_cells'] = max(self.stats['peak_tile_cells'], rows * cells)
        if int(cp.asnumpy(invalid)[0]):
            raise FloatingPointError('NaN score: cannot preserve Rust partial-order semantics')
        result = np.array(offsets, dtype=np.uint64), np.concatenate(pieces)
        if self.profile:
            self.stats['input_transfer_seconds'] += cp.cuda.get_elapsed_time(before_input, after_input) / 1000
            for events in stamps:
                for name, first, last in zip(
                    ('kernel_seconds', 'sort_seconds', 'compact_seconds', 'output_transfer_seconds'),
                    events[:-1], events[1:],
                ):
                    self.stats[name] += cp.cuda.get_elapsed_time(first, last) / 1000
        self.stats['calls'] += 1
        self.stats['input_bytes'] += array.nbytes
        self.stats['returned_bytes'] += sum(value.nbytes for value in result)
        self.stats['provider_seconds'] += time.perf_counter() - started
        return result


_default_scorer = None


def default_scorer():
    global _default_scorer
    if _default_scorer is None:
        _default_scorer = GpuWaveScorer()
    return _default_scorer
