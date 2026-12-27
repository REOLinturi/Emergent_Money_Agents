"""Replay all opening alternatives on CUDA. This is NOT a cycle timer."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab.capture import width

SOURCE = Path(__file__).with_name("offers.cu")
OPTIONS = ("--std=c++14", "--fmad=false", "--ftz=false", "--prec-div=true")


def checked(data):
    rows, keys = data["rows"], data["keys"]
    g, k = int(data["goods"]), int(data["contacts"])
    if not (1 <= g <= 128 and 1 <= k <= 128 and len(rows) and rows.dtype == np.uint32
            and rows.shape == (len(rows), width(g, k)) and rows.flags.c_contiguous
            and keys.dtype == np.uint64 and keys.ndim == 1
            and (rows[-1, 1] == len(keys)) and (rows[:-1, 1] <= rows[1:, 1]).all()):
        raise ValueError("Invalid panel metadata")
    bits = rows[:, 2:10 + 8*k].reshape(-1, 4)
    for i in range(4):
        valid = (1 << max(0, min(32, g - 32*i))) - 1
        if np.any(bits[:, i] & np.uint32(0xffffffff ^ valid)):
            raise ValueError("Invalid tail bits")
    return rows, keys, g, k


def check_scores(rows, keys, counts, values):
    start = 0
    for i, stop in enumerate(rows[:, 1].astype(int)):
        size = stop-start
        if size > values.shape[1] or int(counts[i]) != size:
            raise ValueError(f"actor {rows[i,0]}: {size} vs {int(counts[i])} alternatives")
        a = np.sort(keys[start:stop])
        b = np.sort(values[i, :size])
        if not np.array_equal(a,b):
            j = np.flatnonzero(a != b)[0]
            raise ValueError(f"actor {rows[i,0]} #{j}: expected {a[j]:016x}, got {b[j]:016x}")
        start = stop


def profile_counts(rows, k):
    def pop(bits):
        return np.unpackbits(np.ascontiguousarray(bits).view(np.uint8), axis=-1).sum(axis=-1)
    m = rows[:,10:10+8*k].reshape(-1,k,8)
    supply = m[:,:,:4] & rows[:,None,2:6]
    pay = m[:,:,4:] & rows[:,None,6:10]
    jobs = pop(supply)*pop(pay)-pop(supply & pay)
    sizes = np.diff(rows[:,1].astype(int), prepend=0)
    return dict(pairs=int(jobs.sum()), mean_supply=float(pop(supply).mean()),
                mean_pay=float(pop(pay).mean()), largest=int(max(sizes)), mean=float(sizes.mean()))


def pinned(cp, shape, dtype):
    return np.frombuffer(cp.cuda.alloc_pinned_memory(int(np.prod(shape))*np.dtype(dtype).itemsize),
                         dtype=dtype, count=int(np.prod(shape))).reshape(shape)


class Replay:
    """Prepared input/output, no economic proposal is committed here."""
    def __init__(self, cp, module, rows, g, k, batch, mode, capacity):
        n = len(rows)
        if n % batch or capacity <= 0 or batch <= 0:
            raise ValueError("Use a batch size dividing the sample count and a positive capacity")
        self.device = cp
        self.n, self.batch = n, batch
        self.upload = pinned(cp, rows.shape, np.uint32)
        self.upload[:] = rows
        self.counts = pinned(cp, (n,), np.uint32)
        self.results = pinned(cp, (n,capacity), np.uint64)
        self.src = cp.empty((n,rows.shape[1]),np.uint32)
        self.sizes = cp.empty((n,),np.uint32)
        self.out = cp.empty(self.results.shape, np.uint64)
        self.src.set(self.upload)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.kernel = module.get_function(f"rank_{mode}")
        warps = k*(4 if mode == "tile" else 1)
        self.grid = ((warps+3)//4, batch)
        self.block = (128,)
        self.ranges = []
        for i in range(0,n,batch):
            s = slice(i,i+batch)
            args = (self.src[s], np.int32(rows.shape[1]), np.int32(g), np.int32(k),
                    np.int32(capacity), self.sizes[s], self.out[s])
            self.ranges.append((args, self.upload[s], self.counts[s], self.results[s]))
        cp.cuda.get_current_stream().synchronize()

    def run(self, kind):
        with self.stream as stream:
            t = perf_counter()
            for args, x, c, y in self.ranges:
                if kind != "resident":
                    args[0].set(x,stream=stream)
                args[-2].fill(0)
                self.kernel(self.grid,self.block,args,stream=stream)
                if kind != "resident":
                    args[-2].get(out=c,stream=stream,blocking=False)
                    args[-1].get(out=y,stream=stream,blocking=False)
                if kind == "blocking":
                    stream.synchronize()
            stream.synchronize()
            return (perf_counter()-t)*1e6/self.n

    def timed(self, keys, repeats):
        self.run("blocking")
        check_scores(self.upload,keys,self.counts,self.results)
        times = {key: [] for key in ["resident","streamed","blocking"]}
        for rep in range(repeats):
            order = list(times)
            for name in order[rep%3:] + order[:rep%3]:
                times[name].append(self.run(name))
        check_scores(self.upload,keys,self.counts,self.results)
        return dict(batch=self.batch, microseconds_per_actor=times,
                    median_us={k:median(v) for k,v in times.items()},
                    equal_positive_keys=len(keys))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, default=[1,8,32,128])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    import cupy as cp

    card = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    module = cp.RawModule(code=SOURCE.read_text(encoding="utf-8"), options=OPTIONS)
    report = dict(scope="sampled, already packed inventory opening only; one stream, warm kernels; "
                        "no packing, repair, merge or commits. Pinned input, padded results. "
                        "resident excludes transfers, streamed synchronizes at end, blocking per batch",
                  device=card["name"].decode(), cupy=cp.__version__, priority=priority(),
                  source=digest(SOURCE), options=OPTIONS, manifest=digest(args.manifest), panels=[])
    with AwakeGuard():
        for info in json.loads(args.manifest.read_text(encoding="utf-8"))["panels"]:
            path = Path(info["file"])
            if digest(path) != info["sha256"]:
                raise ValueError(f"Panel changed: {path}")
            with np.load(path) as data:
                rows,keys,g,k = checked(data)
            counts = profile_counts(rows,k)
            # Known max only in the replay. A live path must detect overflow and rescore.
            cap = (1 << max(7,counts["largest"].bit_length()))
            panel = dict(file=str(path), actors=len(rows), reference=info["sha256"],
                         counts=counts, bytes_in=rows.strides[0], bytes_out=cap*8+4, results=[])
            for batch in args.batches:
                for mode in ["peer","tile"]:
                    bench = Replay(cp,module,rows,g,k,batch,mode,cap)
                    result = bench.timed(keys,args.repeats)
                    del bench
                    panel["results"].append(dict(mode=mode, **result))
                    print(path,mode,batch,[round(s,2) for s in result["median_us"].values()],flush=True)
            report["panels"].append(panel)
            _atomic_write_json(args.out,report)


if __name__ == "__main__":
    main()
