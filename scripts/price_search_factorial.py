"""Four-way matched-state search comparison with balanced execution order.

The four extensions stay outside the normal installation. Results are reported
by checkpoint, never by mixing consecutive steps of evolving economies.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_basket_production import timed_cycle
from scripts.benchmark_price_search import check, priority, source_state


NAMES = ("buffer", "obs", "winner", "combo")
COMPARISONS = (("buffer", "obs"), ("buffer", "winner"), ("buffer", "combo"),
               ("winner", "combo"), ("obs", "combo"))


def order(i):
    # All twelve ordered neighbour pairs once, every variant in every position.
    return [NAMES[(j + i) % 4] for j in (0, 1, 3, 2)]


def summarize(rows):
    if not rows or len(rows) % 4:
        raise ValueError("Incomplete block")
    for i, row in enumerate(rows):
        if (row["order"] != order(i) or set(row["seconds"]) != set(NAMES)
                or not all(isfinite(x) and x > 0 for x in row["seconds"].values())):
            raise ValueError("Incomplete, unbalanced or invalid times")
    stats = {}
    for a, b in COMPARISONS:
        times = [r["seconds"][a] / r["seconds"][b] for r in rows]
        first = [r["order"].index(a) < r["order"].index(b) for r in rows]
        center = median(times)
        mad = median(abs(t - center) for t in times)
        directions = {name: median(t for t, f in zip(times, first) if f == flag)
                      for name, flag in ((a, True), (b, False))}
        wins = sum(t > 1 for t in times)
        stats[f"{a}_to_{b}"] = dict(
            ratio=center, wins=wins, by_first=directions, mad=mad,
            screen=wins * 4 >= 3 * len(rows) and min(directions.values()) > 1
                   and center > 1 + max(.02, mad))
    return dict(medians={k: median(r["seconds"][k] for r in rows) for k in NAMES},
                contrasts=stats)


def binaries(root, screen):
    info = json.loads(screen.read_bytes())
    ids = {k: info["tests"][k]["binary"] for k in NAMES[1:]}
    ids["buffer"] = info["control"]
    if len(set(ids.values())) != len(NAMES) or digest(native_binary_path()) != ids["buffer"]:
        raise ValueError("Load the same control and four distinct screened extensions")
    loaded = {"buffer": None}
    for key in NAMES[1:]:
        path = (root / f"{key}_native/_legacy_native_search/_legacy_native_search.pyd").resolve()
        if digest(path) != ids[key]:
            raise ValueError(f"{key} is not the screened binary")
        spec = importlib.util.spec_from_file_location(f"price_{key}._legacy_native_search", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if Path(mod.__file__).resolve() != path or mod in loaded.values():
            raise ValueError("Loaded a different extension")
        loaded[key] = mod
    return loaded, ids


def fingerprint(state):
    h = hashlib.sha256()
    for key, x in sorted(array_fields(state)):
        h.update(repr((key, x.shape, x.dtype.str)).encode())
        if x.size:
            h.update(memoryview(np.ascontiguousarray(x)).cast("B"))
    return h.hexdigest()


def measure(path, loaded, repeats):
    src = source_state(path, False)
    cfg = src.config
    if (cfg.population, cfg.goods, cfg.acquaintances, cfg.active_acquaintances) != (
            10000, 100, 100, 100) or not cfg.experimental_personal_prices:
        raise ValueError("Use full-size active networks with personal price history")
    reference = fingerprint(src.state)
    proof, evidence = None, None
    samples = []
    for i in range(-1, repeats):
        read = {}
        sequence = order(i)
        for pos, k in enumerate(sequence):
            result = timed_cycle(src, "optimized", loaded[k])
            actual = fingerprint(result[0].state)
            if proof is not None and actual != proof:
                raise AssertionError(f"Different array bytes at {path}, {i}, {k}")
            proof = actual
            read[k] = result[2]
            if not pos:
                first = result
            else:
                test = check({"control": first, "candidate": result}, 8)
                if (not test["live"] or not test["control_live"] or not test["equal"]
                        or (evidence is not None and test != evidence)):
                    raise AssertionError(f"Inconsistent run at {path}, {i}, {k}: {test}")
                evidence = test
            del result
        del first
        if fingerprint(src.state) != reference:
            raise AssertionError("A trial altered its starting state")
        record = dict(order=sequence, seconds=read)
        if i < 0:
            warm = record
        else:
            samples.append(record)
        print(path, i, *(f"{read[k]:.4f}" for k in NAMES), flush=True)
    return dict(path=str(path), step=src.cycle + 1, config=asdict(src.config),
                state_sha256=digest(path/"checkpoint_latest.npz"),
                input_arrays=reference, output_arrays=proof, equality=evidence,
                warmup=warm, trials=samples, **summarize(samples))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("tmp"))
    p.add_argument("--screen", type=Path, default=Path("experiment_results/price_search_screen.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--repeats", type=int, default=8)
    args = p.parse_args()
    if args.repeats < 4 or args.repeats % 4:
        p.error("Use a positive multiple of four repetitions")
    if len({v.resolve() for v in args.checkpoints}) != len(args.checkpoints):
        p.error("Supply unique checkpoints")
    _worker_setup(8)
    os.environ.pop("EM_PROFILE_BASKET", None)
    if os.environ.get("EM_PRICE_LIVE") != "1":
        p.error("Set EM_PRICE_LIVE=1")
    modules, hashes = binaries(args.root, args.screen)
    sources = [Path(__file__), args.screen, Path("scripts/benchmark_price_search.py"),
               Path("scripts/benchmark_basket_production.py"), Path("src/emergent_money/legacy_cycle.py")]
    report = dict(scope="optimized engine.step, excluding clone, warmup, metrics export and disk IO",
                  repeats=args.repeats, workers=8, priority=priority(), binaries=hashes,
                  sources={f.name: digest(f) for f in sources}, panels=[])
    with AwakeGuard():
        for checkpoint in args.checkpoints:
            report["panels"].append(measure(checkpoint, modules, args.repeats))
            _atomic_write_json(args.out, report)
