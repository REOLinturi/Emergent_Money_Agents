"""Separate CPU pools and search versions over continuous, fully reported steps in one historical R panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from math import isclose, isfinite
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, COUNTERS, array_fields
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority
from scripts.measure_price_cycles import verify_checkpoint
from scripts.price_search_continuity import (
    CLOCKS, FIRST, LAST, MODULES, compare_engines, credentials, health, originals, scalars,
)
from scripts.price_search_factorial import fingerprint
from scripts.price_search_workers import NAMES, PAIRS, SIZE, measures, order, stats
from scripts.price_verified import read


def sequence(tick):
    # Reversed sequences in both strata, even in the final incomplete four-block group.
    block, step = divmod(tick - FIRST, 5)
    if step == 4:
        return order(2 if block == 9 else block)
    return order(block + step + 1)


def split(rows, label, clock):
    data = [dict(order=r["order"], steps={k: dict(wall=r["times"][k][clock]) for k in NAMES})
            for r in rows]
    seconds = {k:sum(r["steps"][k]["wall"] for r in data) for k in NAMES}
    out = {}
    for a,b in PAIRS:
        ratio = seconds[a]/seconds[b]
        out[a+"_"+b] = dict(**measures(a,b,data), ratio=ratio, saved=1.-1./ratio)
    return dict(n=len(data), panel=label, mean={k:v/len(data) for k,v in seconds.items()}, contrasts=out)


def summary(rows):
    if len(rows) != LAST-FIRST+1:
        raise ValueError("Incomplete panel")
    for t, r in enumerate(rows, FIRST):
        if (r["cycle"]!=t or r["order"]!=sequence(t) or r["saved"]!=(t%5==0)
                or set(r["times"])!=set(NAMES) or not 0<r["accepted"]<=r["attempts"]):
            raise ValueError("Unbalanced or mistimed trials")
        for dt in r["times"].values():
            if (set(dt)!=set(CLOCKS) or not all(isfinite(x) and (x>0 or k=="write" and x==0 and not r["saved"]) for k,x in dt.items())
                    or not isclose(dt["total"],sum(dt[k] for k in CLOCKS[:3]),abs_tol=1.e-7)):
                raise ValueError("Missing or invalid times")
    groups = {"all":rows, "writes":[r for r in rows if r["saved"]],
              "normal":[r for r in rows if not r["saved"]]}
    return {tag:{c:split(records,tag,c) for c in CLOCKS if c!="write" or tag=="writes"}
            for tag, records in groups.items()}


def initialize(root,tmp,threads,folder,expected):
    global TRIAL
    _worker_setup(threads)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    os.environ.pop("EM_PROFILE_BASKET",None)
    identity, module = credentials(root,tmp)
    if identity!=expected or priority()!=64:
        raise ValueError("Unexpected build")
    names = [name for name in NAMES if name.endswith(str(threads))]
    engines = {k:load_checkpoint(folder/"state_450") for k in names}
    compare_engines(*engines.values(),FIRST-1,saved=True)
    TRIAL = threads,engines,module
    return fingerprint(engines[names[0]].state)


def execute(name, folder, work, tick, expected, warm=False):
    threads,engines,module = TRIAL
    if name not in engines or priority()!=64:
        raise ValueError("Wrong pool")
    e = load_checkpoint(folder/"state_450") if warm else engines[name]
    if e.cycle != tick-1:
        raise ValueError("Unexpected cycle")
    chosen = []
    def use():
        chosen.append(True)
        return module
    with ExitStack() as stack:
        if name.startswith("combo"):
            for m in MODULES:
                stack.enter_context(patch(f"emergent_money.{m}._load_native_search_module",use))
        journal = work / (name+("_warm" if warm else "")+".jsonl")
        stream = stack.enter_context(journal.open("a", encoding="utf-8"))
        c0 = process_time()
        t0 = perf_counter()
        snap = e.step()
        t1 = perf_counter()
        report = _metrics_payload(snap,e)
        stream.write(json.dumps(report,allow_nan=False)+"\n")
        stream.flush()
        t2 = perf_counter()
        if tick%5==0:
            save_checkpoint(e,work/name,compressed=False)
        t3 = perf_counter()
        cpu = process_time()-c0
    mode = e._native_basket_execution
    if (mode["rayon_workers"]!=threads or mode["selected"]!="optimized" or not check_live(e)
            or bool(chosen)!=name.startswith("combo") or not np.all(e.state.friend_id>=0)):
        raise ValueError("Different execution or search coverage")
    if report!=expected or len(report)!=78 or e.cycle!=tick:
        raise ValueError(f"{name} {tick}: different metrics")
    if len(list(array_fields(e.state)))!=71:
        raise ValueError("Different layout")
    health(e)
    others = (scalars(e.state),tuple(getattr(e,k) for k in COUNTERS),e.history[-1])
    sig = dict(arrays=fingerprint(e.state), other=hashlib.sha256(repr(others).encode()).hexdigest())
    if tick%5==0 and verify_checkpoint(e,work/name)!=71:
        raise ValueError("Incomplete scheduled write")
    if tick==LAST:
        compare_engines(e, load_checkpoint(folder/"state_500"), LAST, saved=True)
    times = dict(step=t1-t0, report=t2-t1, write=t3-t2, total=t3-t0)
    return sig, times, cpu


def panel(root,tmp,folder,expected,identity,work):
    with ExitStack() as stack:
        pools = {n:stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context("spawn")))
                 for n in SIZE}
        init = [p.submit(initialize,root,tmp,n,folder,identity).result() for n,p in pools.items()]
        if init[0]!=init[1]:
            raise ValueError("Different starting states")
        rows = []
        for i in range(FIRST-1,LAST+1):
            warm = i<FIRST
            tick = max(i,FIRST)
            record = expected[tick][0]
            key = None
            cpu, times = {}, {}
            for name in sequence(i):
                # Await one outcome at a time; the other process stays idle.
                result = pools[int(name[-1])].submit(execute,name,folder,work,tick,record,warm).result()
                sig,times[name],cpu[name] = result
                if key is not None and sig!=key:
                    raise ValueError(f"{name}: state mismatch at {tick}")
                key = sig
            if warm:
                warmup = times
                continue
            rows.append(dict(cycle=tick, order=sequence(i), saved=tick%5==0, attempts=record["proposed_trade_count"],
                             accepted=record["accepted_trade_count"], verified=key, cpu=cpu, times=times))
            if tick%5==0:
                print(tick, " ".join(f"{k}:{times[k]['total']:.3f}" for k in NAMES),flush=True)
    for k in NAMES:
        reports = list(map(json.loads, (work/(k+".jsonl")).read_bytes().splitlines()))
        if reports!=[expected[t][0] for t in range(FIRST,LAST+1)]:
            raise ValueError("Journal mismatch")
    return dict(rows=rows,warmup=warmup,summary=summary(rows),start=init[0])


def sources(root,tmp,runs):
    identity,_ = credentials(root,tmp)
    source = root/"price_search_workers.json"
    d = read(source)
    if (d["stamp"]["identity"]!=identity or
            any(digest(Path(__file__).with_name(k))!=v for k,v in d["stamp"]["code"].items())
            or len(d["panels"])!=8 or d["groups"]["all"]["contrasts"]["combo1_combo8"]["pairs"]!=64):
        raise ValueError("Invalid step measurements")
    for label, item in d["panels"].items():
        path = root/"price_search_workers"/(label+".json")
        if digest(path)!=item["hash"] or dict(hash=digest(path),**stats(read(path)["rows"]))!=item:
            raise ValueError("Wrong trial results")
    folder, logs, criteria = originals(root,runs,"retail",identity["binaries"]["buffer"])
    prior = root/"price_search_continuity_timed.json"
    if (digest(prior)!=d["stamp"]["timed"] or not read(prior)["panels"]["retail"]["all"]["passed"]):
        raise ValueError("Expected uninterrupted history")
    return folder,logs,dict(identity=identity,source=digest(source),criteria=criteria,script=digest(Path(__file__)))


def run(root,runs,tmp):
    folder,expected,stamp = sources(root,tmp,runs)
    dest = root/"price_worker_cycles.json"
    if dest.exists():
        data = read(dest)
    else:
        with tempfile.TemporaryDirectory(dir=tmp) as scratch:
            experiment = panel(root,tmp,folder,expected,stamp["identity"],Path(scratch))
        data = dict(stamp=stamp,**experiment,
                    scope="R 2039; four separate continuous engines, one timed step at a time. "
                          "Journal append, flush and 10 uncompressed writes per engine; not "
                          "initialization, scheduling, extra validation, trace, loading or warmup.")
    if (stamp!=data["stamp"] or data["summary"]!=summary(data["rows"]) or
            any(r["attempts"]!=expected[r["cycle"]][0]["proposed_trade_count"] or
                r["accepted"]!=expected[r["cycle"]][0]["accepted_trade_count"] for r in data["rows"])):
        raise ValueError("Changed benchmark")
    if not dest.exists():
        _atomic_write_json(dest,data)
    print(data["summary"]["all"]["total"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(opt.results,opt.runs,opt.tmp)
