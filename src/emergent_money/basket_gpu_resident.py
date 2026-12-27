"""Isolated one-actor CUDA search experiment; never an economic scheduler.

Filters match Rust's necessary availability gates, not final quantity feasibility.
All opportunities remain resident. A replenished offer can become eligible again.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from .agent_wave_gpu import validate_packed

INVALID = np.uint64(2**64 - 1)


def validated_masks(goods, friends, own, supply, accept, forbidden=None, frontiers=None):
    masks = []
    for name, value, size in (('own', own, goods), ('supply', supply, friends * goods),
                              ('accept', accept, friends * goods)):
        array = np.asarray(value)
        if array.dtype != np.bool_ or array.size != size or not array.flags.c_contiguous:
            raise ValueError(f'{name} must be a contiguous bool mask of size {size}')
        masks.append(array.reshape(-1))
    if forbidden is None:
        forbidden = np.zeros(goods * goods, np.bool_)
    array = np.asarray(forbidden)
    if array.dtype != np.bool_ or array.size != goods * goods or not array.flags.c_contiguous:
        raise ValueError('forbidden must be a contiguous goods-by-goods bool mask')
    masks.append(array.reshape(-1))
    if frontiers is None:
        frontiers = np.zeros(goods, np.uint64)
    array = np.asarray(frontiers)
    if array.dtype != np.uint64 or array.size != goods or not array.flags.c_contiguous:
        raise ValueError('frontiers must be a contiguous uint64 vector, one key per need')
    return (*masks, array.reshape(-1))


def numpy_first_eligible(offsets, keys, goods, friends, own, supply, accept,
                         forbidden=None, frontiers=None):
    """Independent full sorted-row oracle. Frontier is inclusive, not a top-k cap."""
    own, supply, accept, forbidden, frontiers = validated_masks(
        goods, friends, own, supply, accept, forbidden, frontiers)
    result = np.full(goods, INVALID, np.uint64)
    for need in range(goods):
        row = keys[int(offsets[need]):int(offsets[need + 1])]
        local = (row & np.uint64(0xffffffff)).astype(np.int64)
        slot, offer = local // goods, local % goods
        eligible = ((row >= frontiers[need]) & own[offer] & supply[slot * goods + need]
                    & accept[local] & ~forbidden[need * goods + offer])
        indices = np.flatnonzero(eligible)
        if indices.size:
            result[need] = row[indices[0]]
    return result


class GpuResidentBasket:
    """Exhaustive resident keys with compact G-key answers, no sorting/CPU list copy.

    A CPU planner must still validate the returned candidate and advance that
    row's frontier after rejection. Reset relevant frontiers after replenishment
    or dependency changes; never treat a failed trade as permanent exhaustion.
    """

    def __init__(self, packed, goods, friends, max_cells=8_000_000):
        started = time.perf_counter()
        array = validate_packed(packed, 1, goods, friends)
        if goods * goods * friends > max_cells:
            raise ValueError('One-actor workspace exceeds explicit cell budget')
        os.environ.setdefault('CUPY_CACHE_DIR', str(Path(__file__).resolve().parents[2] / 'tmp/wave_gpu_cache'))
        Path(os.environ['CUPY_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
        import cupy as cp
        self.cp, self.goods, self.friends = cp, goods, friends
        source_dir = Path(__file__).parent / 'backend'
        score_source = (source_dir / 'wave_score_kernel.cu').read_text(encoding='utf-8')
        filter_source = (source_dir / 'basket_eligible_kernel.cu').read_text(encoding='utf-8')
        options = ('--fmad=false', '--ftz=false', '--prec-div=true')
        self._score = cp.RawKernel(score_source, 'wave_score_keys', options=options)
        self._score_control = cp.RawKernel(score_source, 'wave_score_control', options=options)
        self.filter = cp.RawKernel(filter_source, 'basket_first_eligible', options=options)
        self.keys = cp.empty((goods, friends * goods), cp.uint64)
        device = cp.asarray(array)
        self._invalid = cp.empty(1, cp.uint32)
        self._rebuild_scores(device)
        self.output = cp.empty(goods, cp.uint64)
        self.masks = [cp.empty(size, cp.uint8) for size in
                      (goods, friends * goods, friends * goods, goods * goods)]
        self.frontiers = cp.empty(goods, cp.uint64)
        self.metadata = dict(cupy_version=cp.__version__,
            runtime_version=cp.cuda.runtime.runtimeGetVersion(),
            kernel_sha256=hashlib.sha256((score_source + filter_source).encode()).hexdigest(),
            resident_key_bytes=self.keys.nbytes, answer_bytes=goods * 8,
            scope='necessary live eligibility only; not final quantity planning or commit')
        self.stats = dict(initialization_seconds=time.perf_counter() - started,
            input_bytes=array.nbytes, queries=0, query_seconds=0.0, returned_bytes=0)

    def _rebuild_scores(self, device, *, validate_on_host=True):
        """Rescore an already validated device input without reallocating keys."""
        self._invalid.fill(0)
        self._score(((self.keys.size + 255) // 256,), (256,),
            (device, self.keys, self._invalid, np.int32(self.goods), np.int32(self.friends),
             np.int64(0), np.int64(self.goods)))
        if validate_on_host and int(self.cp.asnumpy(self._invalid)[0]):
            raise FloatingPointError('NaN score: cannot preserve Rust ordering')

    def initialize_score_control(self, control):
        """Fold score failure into the session's existing compact return flag."""
        self._score_control((1,), (1,), (self._invalid, control))

    def first_eligible(self, own, supply, accept, forbidden=None, frontiers=None):
        started = time.perf_counter()
        masks = validated_masks(self.goods, self.friends, own, supply, accept, forbidden, frontiers)
        for target, source in zip(self.masks, masks[:4]):
            target.set(source.view(np.uint8))
        self.frontiers.set(masks[4])
        self.filter((self.goods,), (256,), (self.keys, *self.masks, self.frontiers,
            self.output, np.int32(self.goods), np.int32(self.friends)))
        result = self.cp.asnumpy(self.output)
        self.stats['queries'] += 1
        self.stats['query_seconds'] += time.perf_counter() - started
        self.stats['input_bytes'] += sum(value.nbytes for value in masks)
        self.stats['returned_bytes'] += result.nbytes
        return result
