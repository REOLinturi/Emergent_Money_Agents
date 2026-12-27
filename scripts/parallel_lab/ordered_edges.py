"""Small, self-contained decision/restart regression for the ordered research build.

Use --control PATH to an isolated combo .pyd. No saved research data required.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import tempfile

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority, read_control
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab.compare import paired
from scripts.price_search_continuity import compare_engines


# Both sides of the layout, window and SIMD boundaries; non-power-of-two
# populations; real empty contacts and recovered rows; distinct demand rules.
CASES = (
    (17, 7, 5, "retail"), (41, 30, 30, "retail"), (67, 63, 31, "buffer-hold"),
    (33, 64, 15, "stocked-hold"), (17, 64, 16, "retail"), (31, 65, 20, "buffer-hold"),
    (32, 99, 26, "retail"), (33, 100, 30, "stocked-hold"),
    (137, 100, 100, "retail"), (66, 127, 34, "buffer-hold"), (129, 128, 128, "stocked-hold"),
)


def trial(index, spec, control, args, folder):
    population, goods, peers, rule = spec
    seed = 62000 + index
    cfg = scaled_config(seed, rule, population, goods, peers)
    if index == 6:
        cfg = replace(cfg, experimental_endogenous_standardization_strength=0.)
    if index == 7:
        cfg = replace(cfg, experimental_local_liquidity_stock_bias=0.)
    if index == 9:
        cfg = replace(cfg, initial_transparency=1.)
    models = {k: SimulationEngine.create(cfg) for k in ("control", "candidate")}
    enabled = goods >= 64 and peers >= 16
    expected = (population + 31) // 32 if enabled else 0
    compare_engines(*models.values(), 0)
    traces = sha256()
    restart = args.steps // 2
    checks = dict(tried=0, accepted=0, quote_repairs=0, closed=0, full_rebuilds=0)
    for i in range(args.steps):
        record = paired(models, control, args, folder, dict.fromkeys(models), i)
        tally = record["tally"]
        if tally[0] != expected or tally[1] != (population if enabled else 0):
            raise AssertionError(f"Wrong number of prepared turns: {tally}")
        traces.update(bytes.fromhex(record["trace"]))
        checks["tried"] += record["attempts"]
        checks["accepted"] += record["accepted"]
        checks["quote_repairs"] += tally[8]
        checks["closed"] += tally[3]
        checks["full_rebuilds"] += tally[9]
        if i+1 == restart:
            save_checkpoint(models["candidate"], folder, compressed=False)
            models["candidate"] = load_checkpoint(folder)
            compare_engines(*models.values(), i+1, saved=True)
    return dict(seed=seed, population=population, goods=goods, peers=peers, rule=rule,
                ordered=enabled, restart=restart, traces=traces.hexdigest(), **checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8, choices=(1, 2, 4, 8))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("Use at least two steps for restart")
    args.mode = "audit"
    _worker_setup(args.workers)
    for key in list(os.environ):
        if key.startswith("EM_LAB_"):
            del os.environ[key]
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1",
                      EM_LAB_KERNEL="ordered", EM_ORDERED_VERIFY="1")
    control = read_control(args.control.resolve())
    if digest(native_binary_path()) == digest(args.control):
        raise ValueError("Reference and candidate must differ")
    data = dict(scope=__doc__, script=digest(Path(__file__)), steps=args.steps,
                workers=args.workers, priority=priority(), binary=digest(native_binary_path()),
                control=digest(args.control), cases=[])
    with AwakeGuard():
        for i, spec in enumerate(CASES):
            with tempfile.TemporaryDirectory(dir="tmp") as work:
                row = trial(i, spec, control, args, Path(work))
                print(i, spec, row["tried"], row["accepted"], flush=True)
                data["cases"].append(row)
        _atomic_write_json(args.out, data)


if __name__ == "__main__":
    main()
