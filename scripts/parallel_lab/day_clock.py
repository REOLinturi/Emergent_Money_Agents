"""GPU scaling clock with directed contacts. Lifted, not repopulated.

Record full economic days including market, snapshot, inequality, JSONL and
periodic uncompressed disk state. CPU speed measurements live separately.
One warmup, no competing timing task, no history pruning. Runs use scratch
directories. Verify each private book on reload; for larger cases without
restart, separately check file sizes and schema. Not a production driver.
"""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields
from emergent_money.long_run import load_checkpoint, _atomic_write_json, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab import day, network, book_checkpoint
from scripts.parallel_lab.ensembles import memory_windows
from scripts.parallel_lab.phenomena import observe
from scripts.parallel_lab.population_cpu import check_state, expand
from scripts.parallel_lab.private_nvrtc import options


def lifted_bytes(state, count):
    # Per-good cultural/market series belong to one market, not one block
    # per replica. Archive overhead is not a remedy for a wrong raw size.
    return sum(x.nbytes*(1 if key.startswith("market.") else count)
               for key, x in array_fields(state))


def measure(cp, kernels, args, folder, count, source, width, report):
    c = load_checkpoint(source)
    raw = lifted_bytes(c.state, count)
    mapped = count > 1 and args.map_history
    backed = count*sum(getattr(c.state, key).nbytes for key in
                       ("friend_purchased", "friend_sold", "transparency")) if mapped else 0
    available = memory_windows()
    if available and (available["available_ram"] < 1.33*raw+3_000_000_000 or
                      available["available_commit"] < (raw-backed) + raw + 4_000_000_000):
        raise MemoryError(f"Need host headroom: {available} vs {raw}")
    if shutil.disk_usage("tmp").free < (3*raw if args.save else 0)+backed+4_000_000_000:
        raise RuntimeError("Need disk headroom")
    engine = expand(c, count, args.seed, history_dir=folder if mapped else None)
    del c
    try:
        _advance(cp, kernels, args, folder, count, source, width, report, engine, raw, available, backed)
    finally:
        if mapped:
            # Release Windows views even on a failed kernel or report, so
            # cleanup cannot replace the original traceback with WinError 267.
            for key in ("friend_purchased", "friend_sold", "transparency"):
                mirror = getattr(engine.state, key)
                if isinstance(mirror, np.memmap):
                    mirror._mmap.close()


def _advance(cp, kernels, args, folder, count, source, width, report, engine, raw, available, backed):
    if sum(x.nbytes for _, x in array_fields(engine.state)) != raw:
        raise ValueError("Wrong number of state bytes after expansion")
    gc.collect()
    n = engine.config.population
    if n > 30000 and args.restart:
        raise ValueError("This host does not support a full simultaneous reload at this size")
    check_state(engine)
    setup = perf_counter()
    dev = day.Day(cp, kernels, engine, width=width, both=args.both, fast_schedule=args.fast_schedule, device_report=args.device_report)
    startup = perf_counter()-setup
    stage = dict(path=str(source), source=digest(source/"checkpoint_latest.npz"),
                 population=n, config=asdict(engine.config), copies=count, seed=args.seed,
                 width=width, mode=dev.mode, tables=raw, allocation=dev.allocated, startup=startup,
                 readout=dev.readout.sha256 if dev.readout else None,
                 memory=available, host_file_bytes=backed, checks=[], rows=[], clocks=[])
    report["panels"].append(stage)
    marks = args.steps+args.warm
    with (folder/"metrics.jsonl").open("x", encoding="utf-8") as file:
        last_file = None
        for i in range(1, marks+1):
            t = i-args.warm
            save = t>0 and args.save>0 and t % args.save == 0
            full = not args.compact or save or i == marks
            start = perf_counter()
            snap, clock = dev.step(engine, full=full)
            advanced = perf_counter()
            record = dev.readout.record(engine, snap) if dev.readout else _metrics_payload(snap, engine)
            measured = perf_counter()
            if args.bounds:
                from scripts.parallel_lab.readout import capacity
                record.update(capacity(engine))
            bounds = perf_counter()-measured
            file.write(json.dumps(record, allow_nan=False)+"\n")
            file.flush()
            shown = perf_counter()
            if save:
                dest = book_checkpoint.save(engine, folder)
            end = perf_counter()
            clock.update(bounds=bounds, warm=t<=0, saved=save, wall=end-start, step=advanced-start,
                         report=shown-advanced, save=end-shown if save else 0.,
                         known=int(np.count_nonzero(engine.state.friend_id>=0)),
                         memory=memory_windows(), free=int(cp.cuda.runtime.memGetInfo()[0]))
            stage["clocks"].append(clock)
            stage["rows"].append(observe(engine, snap, record))
            print(n, width, engine.cycle, clock["accepted"], round(clock["wall"], 3),
                  round(clock["device"], 3), clock["page_count"], flush=True)
            if full:
                check_state(engine)
            if save:
                files = {f.name:f.stat().st_size for f in dest.iterdir()}
                if files["checkpoint_latest.npz"] < raw or files["benefit.npy"] < engine._desk_scores.nbytes:
                    raise RuntimeError("Missing complete checkpoint")
                test = dict(cycle=engine.cycle, files=files)
                if args.restart:
                    other = book_checkpoint.restore(dest)
                    test["restored"] = book_checkpoint.verify(engine, other)
                    if i < marks:
                        del dev
                        gc.collect()
                        engine = other
                        dev = day.Day(cp, kernels, engine, width=width, both=args.both, fast_schedule=args.fast_schedule, device_report=args.device_report)
                    del other
                if last_file is not None:
                    old = last_file.resolve()
                    if old.parent != folder.resolve() or not old.name.startswith("day_"):
                        raise ValueError("Not a temporary generation")
                    for name in ("address_book.json", "benefit.npy", "checkpoint_latest.json",
                                 "checkpoint_latest.npz"):
                        (old/name).unlink()
                    old.rmdir()
                last_file = dest
                stage["checks"].append(test)
            if t==1 or save or i==marks:
                _atomic_write_json(args.out, report)
    clocks = stage["clocks"][args.warm:]
    stage["means"] = {name:float(np.mean([x[name] for x in clocks])) for name in (
        "wall", "step", "setup", "device", "market", "export", "report", "save", "accepted",
        "proposed", "stale", "directed_trades", "known", "bounds")}
    stage["disk_writes"] = sum(sum(x["files"].values()) for x in stage["checks"])
    stage["final"] = network.graph_stats(engine.state.friend_id)
    stage["median_wall"] = float(np.median([x["wall"] for x in clocks]))
    _atomic_write_json(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--copies", type=int, nargs="+", default=[1])
    parser.add_argument("--width", type=int, nargs="+", default=[512])
    parser.add_argument("--pages", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2281)
    parser.add_argument("--both", action="store_true")
    parser.add_argument("--dated", action="store_true", help="Derive the last transparency from dated books")
    parser.add_argument("--small-bank", action="store_true",
                        help="Lossless 24-bit transparency and rank-addressed visit counts")
    parser.add_argument("--bounds", action="store_true", help="Also evaluate all four planner bounds each day")
    parser.add_argument("--device-report", action="store_true",
                        help="CUDA summaries, excluding the four counterfactual capacity bounds")
    parser.add_argument("--fast-schedule", action="store_true")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warm", type=int, default=1)
    parser.add_argument("--save", type=int, default=5)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--map-history", action="store_true",
                        help="Back large host mirrors with temporary files to leave OS commit headroom")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.bounds and not args.device_report:
        parser.error("--bounds only applies to --device-report")
    if (args.out.exists() or min(args.copies)<1 or max(args.copies)>10 or args.warm<0
            or args.steps<1 or args.save<0 or (args.save and args.steps%args.save)
            or (args.restart and (not args.save or args.map_history))):
        parser.error("Use a new report and verify complete periods")
    _worker_setup(8)
    import cupy as cp
    kernels = day.Kernels(cp, args.pages, args.small_bank, args.dated)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    report = dict(scope=__doc__, script=digest(Path(__file__)), runtime=digest(Path(day.__file__)),
                  book_script=digest(Path(book_checkpoint.__file__)), kernel=kernels.sha256, dated=args.dated, small_bank=args.small_bank,
                  gpu=device["name"].decode(), sm=int(device["multiProcessorCount"]),
                  flags=options(cp), pages=args.pages, priority=priority(), restart=args.restart, fast_schedule=args.fast_schedule,
                  steps=args.steps, bounds=args.bounds, warm=args.warm, save=args.save, compact=args.compact, panels=[])
    with AwakeGuard():
        for source in args.checkpoints:
            for count in args.copies:
                for width in args.width:
                    gc.collect()
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
                    with tempfile.TemporaryDirectory(dir="tmp") as work:
                        measure(cp, kernels, args, Path(work), count, source, width, report)
    report["complete"] = True
    _atomic_write_json(args.out, report)


if __name__ == "__main__":
    main()
