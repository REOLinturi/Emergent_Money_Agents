"""Profile one instrumented step per checkpoint, never use these samples for throughput."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority, source_state


def parse_profile(output):
    lines = [line for line in output.splitlines() if line.startswith("EM_PROFILE_BASKET ")]
    if len(lines) != 1:
        raise ValueError(f"Expected one basket profile, got {len(lines)}")
    fields = {}
    for pair in lines[0].split()[1:]:
        name, n = pair.split("=")
        fields[name] = float(n) if name.endswith("_ms") else int(n)
    return fields


def one(path, cold_prices, workers):
    _worker_setup(workers)
    os.environ["EM_PROFILE_BASKET"] = "1"
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    engine = source_state(path, cold_prices)
    with AwakeGuard():
        started = perf_counter()
        snapshot = engine.step()
        profiled = perf_counter() - started
    meta = engine._native_basket_execution
    if meta["selected"] != "optimized" or meta["rayon_workers"] != workers:
        raise ValueError(meta)
    return dict(native=digest(native_binary_path()), source=digest(path/"checkpoint_latest.npz"),
                path=str(path), cold_prices=cold_prices, workers=workers, priority=priority(),
                attempts=snapshot.proposed_trade_count, trades=snapshot.accepted_trade_count,
                live=check_live(engine), cycle=engine.cycle,
                prep=getattr(engine, "_price_pipeline_stats", None), profiled=profiled)


def profile(path, cold_prices, workers):
    # Rust eprintln! bypasses Python's redirect_stderr.
    command = [sys.executable, "-m", "scripts.profile_price_search", "--child",
               "--workers", str(workers), "--checkpoints", str(path)]
    if cold_prices:
        command.append("--cold-prices")
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    record = json.loads(proc.stdout)
    fields = parse_profile(proc.stderr)
    if (fields["attempts"] != record["attempts"] or fields["accepted"] != record["trades"]
            or fields["cycle"] + 1 != record["cycle"]):
        raise ValueError("Profiler and step disagree")
    return dict(**record, profile=fields)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path)
    p.add_argument("--cold-prices", action="store_true")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child:
        print(json.dumps(one(args.checkpoints[0], args.cold_prices, args.workers), allow_nan=False))
    else:
        if not args.out or args.workers < 1:
            p.error("Expected --out and positive workers")
        _worker_setup(args.workers)
        results = dict(scope="Instrumented step, no warmup. Includes timer costs. Not a speed estimate.",
                       panels=[])
        for path in args.checkpoints:
            rec = profile(path, args.cold_prices, args.workers)
            print(path, rec["profile"], flush=True)
            results["panels"].append(rec)
            _atomic_write_json(args.out, results)
