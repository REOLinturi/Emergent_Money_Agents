"""One CUDA block per owner. Offline replay of actual end-of-turn inputs.

There is no second economy here: Rust runs the trades. The two versions of
each observation below are derived from that owner's direct contacts, never
a detached end-of-cycle snapshot. Do not interpret timings as cycle times.
"""
import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _atomic_write_json, load_checkpoint, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import assert_decisions, step
from scripts.benchmark_price_search import check_live, priority, read_control
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab.ensembles import memory_windows
from scripts.parallel_lab.private_nvrtc import precise, options
from scripts.price_search_continuity import MODULES, compare_engines, health


KERNEL = Path(__file__).with_suffix(".cu")
FIELDS = (
    "stock",
    "stock_limit",
    "previous_stock_limit",
    "efficiency",
    "learned_efficiency",
    "recent_production",
    "recent_sales",
    "recent_purchases",
    "recent_inventory_inflow",
    "recent_purchase_value",
    "recent_sales_value",
    "recent_inventory_inflow_value",
    "produced_this_period",
    "produced_last_period",
    "sold_this_period",
    "sold_last_period",
    "purchased_this_period",
    "purchased_last_period",
    "purchase_times",
    "sales_times",
    "sum_period_purchase_value",
    "sum_period_sales_value",
    "spoilage",
    "role",
    "purchase_price",
    "sales_price",
    "reputation_product_experience",
    "reputation_seller_activity",
    "reputation_seller_breadth",
    "talent_mask",
    "base_need",
    "effective_need",
    "memory0",
    "memory1",
    "memory2",
    "memory3",
    "memory4",
    "memory5",
    "memory6",
    "memory7",
    "memory8",
)
# Small independent regressions. Real checkpoints have 100 / 100.
EDGES = ((67, 64, 15, "retail"), (119, 97, 63, "buffer-hold"),
         (129, 128, 128, "stocked-hold"), (128, 100, 100, "retail"))


def widths(sizes):
    sizes = np.asarray(sizes)
    return dict(groups=len(sizes), mean=float(sizes.mean()), maximum=int(sizes.max()),
                median=float(np.median(sizes)), singleton=int(np.count_nonzero(sizes == 1)))


def schedule(contacts, random, trace):
    """Describe read/write hazards only; never choose a peer or authorize a trade.

    A read includes all peers even if no transaction ever succeeds. A write
    includes all deals and conservatively every random-link candidate. WAR
    constraints are needed for direct in-place writers, unlike immutable reads.
    """
    n = len(contacts)
    ends = np.searchsorted(trace[:, 0], np.arange(n), side="right")
    pending, group_writes, group_reads = set(), set(), set()
    observed, owners, inplace = [0], [0], [0]
    last_writer, last_access = [0]*n, [0]*n
    levels = []
    offers, partners = 0, 0
    touches = {w: 0 for w in (2, 4, 8, 16, 32, 64, 128)}
    weights = dict.fromkeys(touches, 0)
    for a, row in enumerate(contacts):
        choices = trace[ends[a-1] if a else 0:ends[a]]
        accepted = choices[choices[:, 6] == 0, 2].astype(int)
        readers = set(row[row >= 0].tolist())
        writers = set(accepted.tolist())
        if not writers <= readers:
            raise AssertionError("Unexpected counterparty")
        offers += len(readers)
        partners += len(writers)
        if random[a] >= 0:
            readers.add(int(random[a]))
            writers.add(int(random[a]))
        readers.add(a)
        writers.add(a)
        nearest = max((i for i in readers if i < a), default=-1)
        for w in touches:
            if nearest >= a//w*w:
                touches[w] += 1
                weights[w] += len(choices)
        # Later actors must see earlier *closures*. Trading itself is still serial.
        if nearest >= owners[-1]:
            owners.append(a)
        # Immutable reads with commits after validation, dependent on realized writes.
        if not readers.isdisjoint(pending):
            observed.append(a)
            pending.clear()
        pending.update(writers)
        if not readers.isdisjoint(group_writes) or not writers.isdisjoint(group_reads):
            inplace.append(a)
            group_writes.clear()
            group_reads.clear()
        group_writes.update(writers)
        group_reads.update(readers)
        # Exact ordering of the recorded conflicts only: an offline upper bound.
        level = 1+max(max(last_writer[i] for i in readers), max(last_access[i] for i in writers))
        levels.append(level)
        for i in writers:
            last_writer[i] = level
        for i in readers:
            last_access[i] = max(last_access[i], level)
    report = dict(known=offers, unique_successes=partners, legal_closing=widths(np.diff(owners+[n])),
                  full_read_versions=widths(np.diff(observed+[n])), full_in_place=widths(np.diff(inplace+[n])),
                  hindsight_dag=widths(np.bincount(levels)[1:]), exposed=touches, attempts_exposed=weights)
    return report, tuple(zip(owners, np.diff(owners+[n]).tolist()))


def check_array(name, actual, reference, old=None):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise AssertionError(f"{name}: wrong shape or precision")
    bits = {4: np.uint32, 8: np.uint64}[reference.itemsize]
    chunk = max(1, 2000000 // max(1, int(np.prod(reference.shape[1:]))))
    for pos in range(0, len(actual), chunk):
        a, b = actual[pos:pos+chunk], reference[pos:pos+chunk]
        bad = (a.view(bits) != b.view(bits)) | ~np.isfinite(a)
        if np.any(bad):
            sub = np.unravel_index(bad.argmax(), bad.shape)
            ix = (pos+sub[0], *sub[1:])
            more = (f" {FIELDS[ix[1]]}, before {old[ix[0], :, ix[2]].tolist()}" if old is not None else "")
            raise AssertionError(f"{name} {ix}: CUDA {actual[ix]!r} Rust {reference[ix]!r}{more}")
    return int(reference.size)


def layout(seq, n, g, k):
    return (np.ascontiguousarray(seq[0].reshape(n, g, len(FIELDS)).transpose(0, 2, 1)),
            seq[1].reshape(n, k), seq[2].reshape(n, k, g), seq[3].reshape(n, k, g))


def measure(cp, repeat, job):
    job()
    cp.cuda.get_current_stream().synchronize()
    samples = []
    for _ in range(repeat):
        t = perf_counter()
        job()
        cp.cuda.get_current_stream().synchronize()
        samples.append(perf_counter()-t)
    return dict(median=median(samples), seconds=samples)


def disagreement(q, r):
    # Chunked so a negative control never needs a second full fp64 tensor.
    cells, people, links, largest, total = 0, 0, 0, 0., 0.
    for i in range(0, len(q), 128):
        d = np.abs(q[i:i+128]-r[i:i+128])
        if not np.isfinite(d).all():
            raise AssertionError("Invalid negative control")
        cells += int(np.count_nonzero(d))
        people += int(np.count_nonzero(d.any(axis=(1, 2))))
        links += int(np.count_nonzero(d.any(axis=2)))
        largest = max(largest, float(d.max()))
        total += float(d.sum(dtype=np.float64))
    return dict(owners=people, contacts=links, cells=cells, maximum=largest,
                mean_changed=total/max(cells, 1))


def replay(cp, kernels, engine, trace, repeats, batches, stale_widths, *, codec=False):
    cfg = engine.config
    n, g, k = cfg.population, cfg.goods, cfg.acquaintances
    (c, ids, random, prior, published, quotes, loss, original, total, seconds) = engine._owner_common
    if len(c) != 17+3*g or len(ids) != n*k or ids.max() >= n or np.any(random >= n):
        raise AssertionError("Invalid owner metadata")
    ids = ids.reshape(n, k)
    diagnostics, bounds = schedule(ids, random, trace)
    raw = layout(engine._owner_before, n, g, k)
    ref = layout(engine._owner_after, n, g, k)
    expected = (*ref, published, loss, quotes.reshape(n, k, g), total)
    inputs = (c, ids, *raw, prior, original)
    inbound, outbound = [sum(a.nbytes for a in lst) for lst in (inputs, expected)]
    cp.get_default_memory_pool().free_all_blocks()
    free = cp.cuda.runtime.memGetInfo()[0]
    if free < (inbound+outbound)*1.25+200_000_000:
        raise RuntimeError(f"Too little free GPU memory: {free} bytes")
    dev = tuple(cp.empty(a.shape, a.dtype) for a in inputs)
    result = tuple(cp.empty(a.shape, a.dtype) for a in expected)
    host = tuple(np.empty_like(a) for a in expected)
    close, read, report = kernels
    g32, k32 = np.int32(g), np.int32(k)
    single = ((0, n),)
    zero = np.int32(0)

    def send():
        for d, arr in zip(dev, inputs):
            d.set(arr)

    def receive():
        for d, arr in zip(result, host):
            d.get(out=arr)

    def run(groups=single):
        for start, count in groups:
            args = (np.int32(start), g32, k32, *dev[:6])
            close((count,), (128,), (*args, *result[:6]))
            read((count,), (128,), (*args, dev[6], result[4], result[6], zero))
        report((1,), (128,), (g32, np.int32(n), result[0], dev[7], result[7]))

    def compare():
        counts = {}
        for j, name in enumerate(("private", "activity", "bought", "sold", "signal",
                                  "individual_loss", "transparency", "aggregate_loss")):
            counts[name] = check_array(name, host[j], expected[j], raw[0] if not j else None)
        return counts

    def full():
        send()
        run()
        receive()

    full()
    counts = compare()
    stats = dict(rust_interval=seconds, input_bytes=inbound, output_bytes=outbound,
                 limits=diagnostics, bit_exact=counts)
    if repeats:
        stats["resident"] = measure(cp, repeats, run)
        stats["pageable_roundtrip"] = measure(cp, min(repeats, 3), full)
    if batches:
        # Poison both output and publication buffers. No group can rely on a
        # result that just happened to be present in the unlimited replay.
        for arr in result:
            arr.fill(cp.nan)
        run(bounds)
        receive()
        compare()
        stats["bounded_verified"] = len(bounds)
        if repeats:
            stats["bounded"] = measure(cp, repeats, lambda: run(bounds))
    stats["stale"] = {}
    for w in stale_widths:
        read((n,), (128,), (zero, g32, k32, *dev[:7], result[4], result[6], np.int32(w)))
        result[6].get(out=host[6])
        stats["stale"]["all" if w < 0 else str(w)] = disagreement(host[6], expected[6])
    if codec:
        from scripts.parallel_lab.transparency_codec import predict
        state=engine.state
        stats["codec"]=predict(cfg,state.friend_id,state.friend_activity,state.friend_purchased,
                              state.friend_sold,state.talent_mask,prior.reshape(n,g),
                              published.reshape(n,g),state.transparency)
    return stats


def validate(cp, kernels, candidate, baseline, control, args, timed):
    with ExitStack() as stack:
        loads = []
        def use():
            loads.append(1)
            return control
        for m in MODULES:
            stack.enter_context(patch(f"emergent_money.{m}._load_native_search_module", use))
        base, left = step(baseline, "optimized", args.workers)
    actual, trace = step(candidate, "optimized", args.workers)
    if not loads or not check_live(candidate) or not check_live(baseline):
        raise AssertionError("Wrong binary or market mode")
    assert_decisions(left, trace)
    if base != actual or _metrics_payload(base, baseline) != _metrics_payload(actual, candidate):
        raise AssertionError("Metrics differ")
    compare_engines(baseline, candidate, candidate.cycle)
    health(candidate)
    del baseline._price_attempts, candidate._price_attempts, left
    stats = replay(cp, kernels, candidate, trace, args.repeats if timed else 0,
                   args.batches, (-1, 16, 64) if timed else (-1,),codec=args.codec)
    del candidate._owner_before, candidate._owner_after, candidate._owner_common
    stats.update(cycle=candidate.cycle, attempts=len(trace), accepted=actual.accepted_trade_count,
                 trace=sha256(memoryview(trace).cast("B") if trace.size else b"").hexdigest())
    print(candidate.cycle, len(trace), stats["stale"]["all"]["owners"],
          round(stats.get("resident", {}).get("median", 0), 5), flush=True)
    return stats


def source(cp, kernels, control, args, index=None, path=None):
    if path:
        baseline, candidate = load_checkpoint(path), load_checkpoint(path)
        key = digest(path/"checkpoint_latest.npz")
        steps = args.steps
    else:
        n, g, k, rule = EDGES[index]
        cfg = scaled_config(8100+index, rule, n, g, k)
        if index == 1:
            cfg = replace(cfg, initial_transparency=1.)
        if index == 3:
            cfg = replace(cfg, use_value_price_floor_fraction=0.)
        baseline, candidate = (SimulationEngine.create(cfg) for _ in range(2))
        key, steps = f"edge{index}", args.edge_steps
    record = dict(path=str(path) if path else None, source=key, config=asdict(candidate.config),
                  start=candidate.cycle, records=[])
    compare_engines(baseline, candidate, candidate.cycle)
    for _ in range(steps):
        record["records"].append(validate(cp, kernels, candidate, baseline, control, args, path is not None))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="*", default=[])
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--edge-steps", type=int, default=4)
    parser.add_argument("--codec",action="store_true")
    parser.add_argument("--batches", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    if (args.steps < 1 or args.repeats < 0 or args.edge_steps < 0 or not 1 <= args.workers <= 8
            or not args.checkpoints and not args.edge_steps):
        parser.error("Use positive steps and 1-8 workers")
    _worker_setup(args.workers)
    os.environ.update(EM_OWNER_CAPTURE="1", EM_PRICE_LIVE="1", EM_NATIVE_BASKET_SEARCH="optimized")
    control = read_control(args.control.resolve())
    if digest(native_binary_path()) == digest(args.control):
        raise ValueError("Reference and capture builds must differ")
    import cupy as cp
    card = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    module = precise(cp, KERNEL.read_text(encoding="utf-8"))
    kernels = [module.get_function(n) for n in ("close_owner", "read_contacts", "total_loss")]
    data = dict(scope=__doc__, workers=args.workers, priority=priority(), binary=digest(native_binary_path()),
                control=digest(args.control), kernel=digest(KERNEL), script=digest(Path(__file__)),
                device=card["name"].decode(), cupy=cp.__version__, compile=options(cp), compiler="direct NVRTC", fields=FIELDS,
                note="Rust interval is instrumented and cache-warm; not a speedup denominator. "
                     "Legal closing groups delay only closing, against captured serial outcomes. "
                     "No reporting, checkpoint, packing or trading in CUDA clock.",
                panels=[])
    if args.codec:
        data["codec"]=digest(Path(__file__).with_name("transparency_codec.py"))
    with AwakeGuard():
        if args.edge_steps:
            for index in range(len(EDGES)):
                data["panels"].append(source(cp, kernels, control, args, index=index))
                _atomic_write_json(args.out, data)
        for path in args.checkpoints:
            mem = memory_windows()
            if mem and min(mem.values()) < 17_000_000_000:
                raise RuntimeError(f"Insufficient RAM or commit margin for large tables: {mem}")
            data["panels"].append(source(cp, kernels, control, args, path=path))
            _atomic_write_json(args.out, data)


if __name__ == "__main__":
    main()
