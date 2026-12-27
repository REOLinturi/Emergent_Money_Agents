"""Interleaved single-economy experiment. Threads and algorithm are separate factors.

Only one process steps at a time. Each process owns a Rayon pool for its lifetime.
Initial traces, warmup, state hashing and source cloning are outside timing.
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
from types import SimpleNamespace

import numpy as np

from emergent_money.agent_wave_probe import COUNTERS, _worker_setup, array_fields, native_binary_path
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_basket_production import clone
from scripts.benchmark_price_search import priority, read_control
from scripts.parallel_lab.compare import run_one
from scripts.parallel_lab.screen import set_variant
from scripts.price_search_continuity import health, scalars
from scripts.price_search_factorial import fingerprint

WORK = None


def state_id(e, report):
    if len(list(array_fields(e.state))) != 71:
        raise ValueError("Unexpected state layout")
    extra = (scalars(e.state), tuple(getattr(e, k) for k in COUNTERS), e.history, report)
    return dict(arrays=fingerprint(e.state), rest=hashlib.sha256(repr(extra).encode()).hexdigest())


def check_source(e):
    c = e.config
    shape = (c.population, c.goods, c.acquaintances, c.active_acquaintances,
             c.demand_candidates, c.supply_candidates)
    if (shape != (10000, 100, 100, 100, 100, 100)
            or not c.experimental_session_replan_after_trade or not c.experimental_personal_prices):
        raise ValueError("Expected complete 10k/100/100 private-price replan")
    return dict(cycle=e.cycle, config=asdict(c), known=int(np.count_nonzero(e.state.friend_id >= 0)),
                arrays=fingerprint(e.state))


def opened(path, threads, control):
    global WORK
    if WORK is not None:
        raise RuntimeError("Close the previous panel")
    _worker_setup(threads)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    os.environ.pop("EM_PROFILE_BASKET", None)
    a = native_binary_path()
    if digest(a) == digest(control):
        raise ValueError("The control must be a different binary")
    module = read_control(control.resolve())
    if Path(module.__file__).resolve() != control.resolve():
        raise ValueError("Wrong control")
    e = load_checkpoint(path)
    WORK = (threads, module, e)
    return dict(**check_source(e), priority=priority(), binary=digest(a),
                control=digest(control), source=digest(path/"checkpoint_latest.npz"))


def closed():
    global WORK
    key = fingerprint(WORK[2].state)
    WORK = None
    return key


def trial(name, audit):
    threads, module, source = WORK
    set_variant(name)
    if audit and name != "control":
        os.environ["EM_LAB_VERIFY"] = "1"
    e = clone(source)
    args = SimpleNamespace(mode="audit" if audit else "step", workers=threads)
    snap, trace, record, time = run_one(e, module if name == "control" else None, args, None, None)
    priority()
    if len(record) != 78 or e.cycle != source.cycle+1:
        raise ValueError("Changed report or step")
    out = dict(signature=state_id(e, record), attempted=snap.proposed_trade_count,
               settled=snap.accepted_trade_count)
    if trace is not None:
        health(e)
        if not np.isfinite(trace).all():
            raise ValueError("Nonfinite attempt")
        out["trace"] = hashlib.sha256(memoryview(trace).cast("B") if trace.size else b"").hexdigest()
    else:
        out["time"] = dict(step=time["step"], cpu=time["cpu"])
    return out


def paired(rows, anchor, test):
    values = [r["times"][anchor]["step"]/r["times"][test]["step"] for r in rows]
    flags = [r["order"].index(anchor) < r["order"].index(test) for r in rows]
    if sum(flags)*2 != len(flags):
        raise ValueError("Unbalanced design")
    center = median(values)
    mad = median(abs(v-center) for v in values)
    wins = sum(r > 1 for r in values)
    both = [median(v for v, f in zip(values, flags) if f == before) for before in (True, False)]
    ratio = (sum(r["times"][anchor]["step"] for r in rows)
             / sum(r["times"][test]["step"] for r in rows))
    return dict(n=len(values), median=center, mad=mad, wins=wins, by_order=both, ratio=ratio,
                passed=(len(values) >= 4 and wins >= .75*len(values)
                        and center > 1+max(.02, mad) and min(both) > 1))


def schedule(names, i):
    # Mirror every pair, rotate the first condition between pairs.
    j = (i//2) % len(names)
    order = names[j:] + names[:j]
    return order[::-1] if i % 2 else order


def statistics(rows, names):
    fields = {}
    for k in names:
        steps = [r["times"][k]["step"] for r in rows]
        fields[k] = dict(median=median(steps), mean=sum(steps)/len(steps),
                         occupation=sum(r["times"][k]["cpu"] for r in rows)/sum(steps))
    contrasts = {a+" / "+b: paired(rows, a, b) for i, a in enumerate(names) for b in names[i+1:]}
    return dict(columns=fields, contrasts=contrasts)


def measure(path, pools, args, arms):
    # Synchronous .result() by design: no competing CPU/GPU timings.
    sources = [pool.submit(opened, path, n, args.control).result() for n, pool in pools.items()]
    if any(s != sources[0] for s in sources):
        raise ValueError("Different initializations")
    evidence = None
    rows = []
    for i in range(-2, args.repeats):
        order = schedule(list(arms), i)
        times = {}
        for label in order:
            n, name = arms[label]
            item = pools[n].submit(trial, name, i == -2).result()
            timing = item.pop("time", None)
            if evidence is None:
                evidence = item
            expected = evidence if i == -2 else {k: v for k, v in evidence.items() if k != "trace"}
            if item != expected:
                raise ValueError(f"{path} {label}: economic result or trace changed")
            times[label] = timing
        if i >= 0:
            rows.append(dict(order=order, times=times))
        print(path, i, "trace ok" if i == -2 else [round(times[k]["step"], 3) for k in arms],
              flush=True)
    for pool in pools.values():
        if pool.submit(closed).result() != sources[0]["arrays"]:
            raise ValueError("Mutated source")
    return dict(path=str(path), origin=sources[0], evidence=evidence, records=rows,
                summary=statistics(rows, list(arms)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True, help="names e.g. control:8 lanes:1 cpu32:8")
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    arms = {}
    for label in args.arms:
        name, n = label.rsplit(":", 1)
        if label in arms or int(n) not in (1, 2, 4, 8):
            parser.error("Use distinct arms with one, two, four or eight workers")
        set_variant(name)
        arms[label] = (int(n), name)
    set_variant("control")
    if len(arms) < 2 or args.repeats < 2 or args.repeats % 2 or len(set(args.checkpoints)) != len(args.checkpoints):
        parser.error("Use at least two arms, even repeat count and different checkpoints")
    _worker_setup(8)
    meta = dict(scope=__doc__, arms=list(arms), code=digest(Path(__file__)), panels=[])
    with AwakeGuard(), ExitStack() as stack:
        pools = {n: stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=mp.get_context("spawn"), initializer=_worker_setup, initargs=(n,)))
            for n in sorted({c[0] for c in arms.values()})}
        for path in args.checkpoints:
            meta["panels"].append(measure(path, pools, args, arms))
            meta["summary"] = statistics([r for p in meta["panels"] for r in p["records"]], list(arms))
            _atomic_write_json(args.out, meta)


if __name__ == "__main__":
    main()
