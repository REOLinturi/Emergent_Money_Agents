"""Throughput for independent economies, NOT the latency of a single economy.

Each worker owns one world. There is no shared simulated market or order.
Paired schedules use the same tasks, from RAM, with no report or file IO in
the timer. With --offload-last both schedules run concurrently and only
one independent world changes computation device. The group interval runs from the first engine start to the last
finish (cross-process perf_counter). It includes inter-step dispatch gaps.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json, _metrics_payload, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority
from scripts.benchmark_basket_production import clone
from scripts.parallel_lab.screen import set_variant
from scripts.parallel_lab.workers import check_source, paired, state_id
from scripts.price_search_continuity import health

STATE = None


def memory_windows():
    if os.name != "nt":
        return None
    import ctypes
    data = (ctypes.c_uint64*8)()
    data[0] = ctypes.sizeof(data)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(data)):
        raise ctypes.WinError()
    return dict(available_ram=int(data[2]), available_commit=int(data[4]))


def open_source(path, workers, variant):
    global STATE
    _worker_setup(workers)
    set_variant(variant)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    os.environ.pop("EM_PROFILE_BASKET", None)
    model = load_checkpoint(path)
    STATE = [model, workers, None, None]
    return dict(path=str(path), source=digest(path/"checkpoint_latest.npz"),
                **check_source(model), policy=priority(), binary=digest(native_binary_path()))


def prepare(variant):
    set_variant(variant)
    if STATE[2] is not None:
        raise RuntimeError("Collect the previous output first")
    STATE[2] = clone(STATE[0])


def advance(steps):
    e = STATE[2]
    if e is None or STATE[3] is not None:
        raise RuntimeError("Not a new world")
    priority()
    snaps = []
    byte_count = 0
    missed = 0
    start = perf_counter()
    cpu = process_time()
    for _ in range(steps):
        snaps.append(e.step())
        if os.environ.get("EM_LAB_DEVICE") == "cuda":
            byte_count += sum(e._parallel_bytes)
            missed += e._parallel_window[2]
    spent = process_time()-cpu
    stop = perf_counter()
    STATE[3] = snaps
    if os.environ.get("EM_LAB_DEVICE") == "cuda" and (byte_count == 0 or missed):
        raise RuntimeError(f"No GPU work or capacity fallback: bytes={byte_count}, misses={missed}")
    return dict(start=start, stop=stop, step=(stop-start)/steps, cpu=spent, cuda_bytes=byte_count)


def inspect():
    model, threads, e, snaps = STATE
    if (e.cycle != model.cycle+len(snaps) or not check_live(e)
            or e._native_basket_execution["rayon_workers"] != threads
            or e._native_basket_execution["selected"] != "optimized"
            or e._parallel_kernel != os.environ["EM_LAB_KERNEL"]
            or bool(e._parallel_window[0]) != ("EM_LAB_WIDTH" in os.environ)):
        raise RuntimeError("Incorrect search mode or cycle count")
    health(e)
    items = [asdict(x) for x in snaps]
    data = dict(attempts=sum(x.proposed_trade_count for x in snaps),
                accepted=sum(x.accepted_trade_count for x in snaps),
                signature=state_id(e, _metrics_payload(snaps[-1], e)),
                snapshots=hashlib.sha256(repr(items).encode()).hexdigest())
    STATE[2:] = [None, None]
    return data


def group(pools, steps, parallel, order, variants):
    for i in order:
        pools[i].submit(prepare, variants[i]).result()
    # Do not let early finishers clone, hash or inspect while another world runs.
    if parallel:
        futures = {j: pools[j].submit(advance, steps) for j in order}
        times = [futures[j].result() for j in range(len(pools))]
    else:
        results = {j: pools[j].submit(advance, steps).result() for j in order}
        times = [results[j] for j in range(len(pools))]
    signature = [pool.submit(inspect).result() for pool in pools]
    start = min(t["start"] for t in times)
    end = max(t["stop"] for t in times)
    overlap = min(t["stop"] for t in times)-max(t["start"] for t in times)
    if (overlap > 0) != parallel:
        raise ValueError(f"Bad process overlap: {overlap}")
    seconds = end-start
    for t in times:
        t["start"] -= start
        t["stop"] -= start
    return signature, dict(step=seconds, paths=times, parallel_seconds=max(0., overlap),
                           occupation=sum(t["cpu"] for t in times)/seconds,
                           seconds_per_world_step=seconds/(steps*len(pools)))


def run(args, ctx, threads):
    data = dict(scope=__doc__, variant=args.variant, threads_per_world=threads, steps=args.steps,
                repeats=args.repeats, before=memory_windows(), script=digest(Path(__file__)))
    size = len(args.checkpoints)
    # A full clone occupies more than a gigabyte. Leave space for the desktop,
    # worker processes, step temporaries, and CUDA if explicitly requested.
    if data["before"] and min(data["before"].values()) < (5*size+4)*2**30:
        raise MemoryError("Not enough free RAM/commit for this group; try a smaller group")
    names_in_order = ["cpu", "mixed"] if args.offload_last else ["serial", "concurrent"]
    data["offload_last"] = args.offload_last
    if args.offload_last:
        from scripts.parallel_lab.replay import SOURCE
        data["cuda"] = digest(SOURCE)
    rows = []
    with ExitStack() as stack:
        pools = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=ctx, initializer=_worker_setup, initargs=(threads,)))
            for _ in range(size)]
        sources = [pool.submit(open_source, src, threads, args.variant).result()
                   for pool, src in zip(pools, args.checkpoints)]
        if (len({s["config"]["seed"] for s in sources}) != size
                or len({s["binary"] for s in sources}) != 1):
            raise ValueError("Use independent seeds and the same binary")
        data["worlds"] = sources
        reference = None
        for rep in range(-1, args.repeats):
            names = names_in_order.copy()
            if rep%2:
                names.reverse()
            who = [(j+rep) % size for j in range(size)]
            row = dict(order=names, worlds=who, times={})
            for k in names:
                variants = [args.variant] * size
                if k == "mixed":
                    variants[-1] = args.offload_last
                signature, times = group(pools, args.steps, k != "serial", who, variants)
                if reference is None:
                    reference = signature
                if reference != signature:
                    raise RuntimeError("Different simulation result across experimental conditions")
                row["times"][k] = times
            print(rep, [(k, round(row["times"][k]["step"], 3)) for k in names], flush=True)
            if rep >= 0:
                rows.append(row)
    data.update(records=rows, signatures=reference, speedup=paired(rows, *names_in_order))
    data["summary"] = {
        k: dict(seconds=median(r["times"][k]["step"] for r in rows),
                seconds_per_world_step=median(r["times"][k]["seconds_per_world_step"] for r in rows),
                occupation=median(r["times"][k]["occupation"] for r in rows),
                step_per_path=[median(r["times"][k]["paths"][j]["step"] for r in rows)
                               for j in range(size)])
        for k in names_in_order}
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--variant", default="lanes")
    parser.add_argument("--offload-last", help="compare two parallel schedules; last world uses this CUDA variant in B")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    n = len(args.checkpoints)
    if (not 2 <= n <= 4 or args.threads < 1 or n*args.threads > 8 or args.steps < 1
            or args.repeats < 2 or args.repeats % 2 or args.variant == "control"
            or "gpu" in args.variant):
        parser.error("Use 2-4 CPU worlds, <=8 total Rayon workers and a positive even repeat count")
    if args.offload_last and not args.offload_last.startswith("gpu"):
        parser.error("--offload-last requires a GPU variant")
    _worker_setup(8)
    with AwakeGuard():
        result = run(args, mp.get_context("spawn"), args.threads)
        _atomic_write_json(args.out, result)


if __name__ == "__main__":
    main()
