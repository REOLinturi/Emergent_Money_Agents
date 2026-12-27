"""Private, bounded transfer buffers for the experimental Rust window (same thread)."""
from functools import lru_cache
import os

import numpy as np

from scripts.parallel_lab.capture import width
from scripts.parallel_lab.replay import OPTIONS, SOURCE, pinned


class Workspace:
    def __init__(self, cp, n, k, batch, capacity, table, heads, signs, linear, sparse=False, resident=False, width_hint=0,joined=False):
        module = cp.RawModule(code=SOURCE.read_text(encoding="utf-8"), options=OPTIONS)
        stride = width(n,k) - (3*n*k if table else 0)
        self.capacity = capacity
        if sparse:
            stride = 10 + (12 if joined else 8)*k + (0 if resident else k*n) + capacity
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.heads = heads
        method = ("leader_" if heads else "rank_")+("table" if table else "tile")
        if signs:
            method = "rank_linear" if linear else "rank_signs"
        if table and signs:
            method = "rank_joined" if joined else "rank_cycle" if resident else "rank_short" if sparse else "rank_book"
        self.kernel = module.get_function(method)
        self.grid = (k,batch)
        self.upload = pinned(cp, (batch*stride,), np.uint32)
        self.counts = pinned(cp, (batch,), np.uint32)
        self.values = pinned(cp, (batch,3*capacity if joined else 2*capacity if signs else n*heads if heads else capacity), np.uint64)
        self.prices = pinned(cp, (max(width_hint,batch)*3*n,), np.uint32)
        self.src = cp.empty(self.upload.shape, np.uint32)
        self.count, self.out = cp.empty(batch,np.uint32), cp.empty(self.values.shape,np.uint64)
        self.args = (self.src,np.int32(stride),np.int32(n),np.int32(k),np.int32(heads or capacity),
                     self.count,self.out)
        cp.cuda.get_current_stream().synchronize()

    def submit(self, book=None, start=0, size=0, initial=None):
        with self.stream as stream:
            if size:
                book[start:start+size].set(self.prices[:size],stream=stream)
            self.src.set(self.upload,stream=stream)
            self.count.fill(0)
            if self.heads:
                self.out.fill(0)
            args = self.args if book is None else self.args+(book,)
            if initial is not None:
                args += initial
            self.kernel(self.grid,(128,),args,stream=stream)
            self.count.get(out=self.counts,stream=stream,blocking=False)
            self.out.get(out=self.values,stream=stream,blocking=False)

    def finish(self):
        self.stream.synchronize()
        return self.counts, self.values


@lru_cache(maxsize=6)
def workspace(n,k,batch,capacity,table,heads,signs,linear,sparse=False,resident=False,width_hint=0,joined=False):
    import cupy
    if joined and (not sparse or resident):
        raise ValueError("joined requires non-resident sparse packets")
    if (resident and not sparse) or not 0 <= width_hint <= 128:
        raise ValueError("Invalid snapshot request")
    if (signs and heads) or (linear and not signs) or (sparse and not (table and signs and linear)):
        raise ValueError("signs expects plain GPU packets")
    if not (0 < batch <= 128 and 0 < capacity <= 65536 and 0 < n <= 128 and 0 < k <= 128 and 0 <= heads <= 32):
        raise ValueError("Unsupported device experiment geometry")
    return Workspace(cupy,n,k,batch,capacity,table,heads,signs,linear,sparse,resident,width_hint,joined)


def reserve(n,k,batch,table=False,heads=0,signs=False,linear=False,sparse=False,resident=False,need=0,width_hint=0,joined=False):
    capacity = int(os.environ.get("EM_LAB_CAPACITY","8192"))
    if need:
        capacity = min(capacity,need)
    handle = workspace(n,k,batch,capacity,table,heads,signs,linear,sparse,resident,width_hint,joined)
    handle.stream.synchronize()
    return handle


def publish(book, start, data):
    import cupy
    # Synchronous update of a small contiguous slice after the prior batch
    # has completed. This table is owned by one simulated cycle only.
    if book is None:
        if start:
            raise ValueError("Unexpected initial quote offset")
        book = cupy.empty(data.shape, dtype=np.uint32)
    book[start:start+len(data)].set(data)
    cupy.cuda.get_current_stream().synchronize()
    return book

def start_book(peers, values):
    import cupy
    # Synchronous upload, for a single cycle. Only the issuer's incoming
    # quotes can be reused: a peer may already have finalized their turn.
    result = (cupy.asarray(peers, order="C"), cupy.asarray(values, order="C"))
    cupy.cuda.get_current_stream().synchronize()
    return result
