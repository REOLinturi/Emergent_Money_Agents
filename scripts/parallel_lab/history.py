"""Private end-of-turn reputation and transparency, in the live ordered cycle.

One block per owner. In live mode Rust proves no earlier member
was requested by a later member. Evening mode reads yesterday's reports
only, after trading. Financial and physical updates stay serial.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.parallel_lab.replay import pinned
from scripts.parallel_lab.private_nvrtc import precise


class Group:
    def __init__(self, n, k, limit):
        import cupy as cp
        self.n, self.k, self.limit = n, k, limit
        self.send = k + n + k + 2*k*n
        self.receive = k + 3*k*n + 3*n
        self.inputs = pinned(cp, (limit*self.send,), np.float32)
        self.outputs = pinned(cp, (limit*self.receive,), np.float32)
        self.device_in = cp.empty(self.inputs.shape, np.float32)
        self.device_out = cp.empty(self.outputs.shape, np.float32)
        module = precise(cp, Path(__file__).with_suffix(".cu").read_text(encoding="utf-8"))
        self.close = module.get_function("owner_history")
        self.stream = cp.cuda.Stream(non_blocking=True)
        cp.cuda.get_current_stream().synchronize()

    def initialize(self, initial, horizon, discount, strength, scale, original, frozen):
        import cupy as cp
        if original.size % self.n or scale.size != self.n:
            raise ValueError("Invalid history signal shape")
        self.start = 0
        self.population = original.size // self.n
        self.scale = cp.asarray(scale, dtype=cp.float64)
        self.prior = cp.asarray(original, dtype=cp.float64)
        self.latest = cp.empty_like(self.prior)
        self.args = (np.int32(self.n), np.int32(self.k), np.float64(initial),
                     np.float64(horizon), np.float32(discount), np.float64(strength),
                     self.scale, self.prior, self.latest, self.device_in, self.device_out, np.int32(frozen))
        cp.cuda.get_current_stream().synchronize()
        return self

    def learn(self, values):
        import cupy as cp
        if values.shape != (17+3*self.n,):
            raise ValueError("Invalid owner parameters")
        code = Path(__file__).with_name("owner.cu").read_text(encoding="utf-8")
        self.price = precise(cp, code).get_function("owner_prices")
        # Independent storage from contact buffers; no outstanding request
        # may survive compute() or be read by another world.
        self.local = pinned(cp, (41*self.n*self.limit,), np.float64)
        self.closed = pinned(cp, self.local.shape, np.float64)
        self.packet = cp.empty(self.local.shape, np.float64)
        self.updated = cp.empty_like(self.packet)
        self.params = cp.asarray(values)
        cp.cuda.get_current_stream().synchronize()

    def compute(self, count):
        if not (0 < count <= self.limit):
            raise ValueError("Invalid owner group size")
        size = 41*self.n*count
        with self.stream as stream:
            self.packet[:size].set(self.local[:size], stream=stream)
            self.price((count,), (128,), (np.int32(self.n), self.params, self.packet, self.updated),
                       stream=stream)
            self.updated[:size].get(out=self.closed[:size], stream=stream, blocking=False)
        stream.synchronize()
        return self.closed[:size]

    def run(self, start, count):
        if not (start == self.start and 0 < count <= self.limit and start+count <= self.population):
            raise ValueError("Inconsistent history publication request")
        self.start += count
        a, b = self.send*count, self.receive*count
        with self.stream as stream:
            self.device_in[:a].set(self.inputs[:a], stream=stream)
            self.close((count,), (128,), (np.int32(start), *self.args), stream=stream)
            self.device_out[:b].get(out=self.outputs[:b], stream=stream, blocking=False)
        stream.synchronize()
        return self.outputs[:b]


# Only the fixed-size transfer buffers are reused; never reuse publications.
@lru_cache(maxsize=2)
def workspace(n, k, limit):
    if not (1 <= n <= 128 and 1 <= k <= 128 and 1 <= limit <= 2048):
        raise ValueError("Unsupported history geometry")
    return Group(n, k, limit)


def begin(n, k, limit, *args):
    return workspace(n, k, limit).initialize(*args)
