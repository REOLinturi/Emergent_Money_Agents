"""Separate CPU worker count from search implementation. No concurrent timed steps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
from math import isfinite
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, COUNTERS, array_fields
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import step
from scripts.benchmark_basket_production import clone
from scripts.benchmark_price_search import check_live, priority
from scripts.price_search_continuity import MODULES, credentials, originals, scalars, health
from scripts.price_search_factorial import fingerprint
from scripts.price_verified import read, ENDPOINTS

SIZE = (1,8)
NAMES = ("buffer1","combo1","buffer8","combo8")
PAIRS = (("buffer1","buffer8"),("combo1","combo8"),("buffer1","combo1"),("buffer8","combo8"))
TRIALS = 8
ORIGINS = (101,201,251,501,1001,2001)
WORK = None


def order(i):
    return [NAMES[(j+i)%4] for j in (0,1,3,2)]


def measures(a,b,rows):
    ratios = [r["steps"][a]["wall"]/r["steps"][b]["wall"] for r in rows]
    ins = [r["order"].index(a)<r["order"].index(b) for r in rows]
    if sum(ins)*2!=len(rows):
        raise ValueError("Unbalanced order")
    v = median(ratios)
    mad = median(abs(x-v) for x in ratios)
    wins = sum(r>1. for r in ratios)
    by_first = {k:median(r for r,first in zip(ratios,ins) if first==flag)
                for k,flag in ((a,True),(b,False))}
    return dict(pairs=len(rows),median=v,mad=mad,wins=wins,by_first=by_first,
                passed=(wins*4>=3*len(rows) and v>1.+max(.02,mad) and min(by_first.values())>1.))


def stats(rows):
    if not rows or len(rows)%TRIALS:
        raise ValueError("Incomplete panel")
    for i,r in enumerate(rows):
        if r["order"]!=order(i) or set(r["steps"])!=set(NAMES):
            raise ValueError("Missing or repeated trial")
        for t in r["steps"].values():
            if set(t)!={"wall","cpu"} or not all(isfinite(x) and x>0 for x in t.values()):
                raise ValueError("Invalid process timing")
    columns = {}
    for k in NAMES:
        times = [r["steps"][k] for r in rows]
        wall = sum(x["wall"] for x in times)
        cpu = sum(x["cpu"] for x in times)
        columns[k] = dict(seconds=wall,mean=wall/len(rows),cpu=cpu,occupation=cpu/wall,
                          median=median(x["wall"] for x in times),
                          median_occupation=median(x["cpu"]/x["wall"] for x in times))
    contrasts = {}
    for a,b in PAIRS:
        ratio = columns[a]["seconds"]/columns[b]["seconds"]
        contrasts[a+"_"+b] = dict(**measures(a,b,rows),ratio=ratio,saved=1.-1./ratio)
    return dict(cells=columns,contrasts=contrasts)


def read_inputs(root,runs,tmp):
    identity,module = credentials(root,tmp)
    previous = root/"price_search_continuity_trace.json"
    wall = root/"price_search_continuity_timed.json"
    main = root/"price_verified_3000.json"
    proof = read(main)
    if (proof["native"]!=identity["binaries"]["buffer"] or read(previous)["identity"]!=identity
            or read(wall)["identity"]!=identity or not all(p["all"]["passed"] for p in read(wall)["panels"].values())):
        raise ValueError("Continuity not proven")
    stamp = dict(identity=identity,trace=digest(previous),timed=digest(wall),history=digest(main),
                 code={k:digest(Path(__file__).with_name(k)) for k in
                       ("price_search_factorial.py","benchmark_basket_production.py",Path(__file__).name)})
    cases = {}
    for last in ENDPOINTS:
        audit = root/f"price_target_material_{last}.json"
        if digest(audit)!=proof["sources"][audit.name]:
            raise ValueError("Wrong material comparison")
        for t in read(audit)["panels"]:
            tick = t["start"]+1
            if tick not in ORIGINS:
                continue
            folder = runs/"price_target_fast"/f"state_{tick-1}"
            if folder.resolve()!=Path(t["path"]).resolve() or t["report"]["cycle"]!=tick:
                raise ValueError("Unexpected checkpoint")
            cases[f"R_{tick}"] = (folder,t["report"],t["cycles"][0]["trace_sha256"],t["source_sha256"])
    if tuple(cases)!=tuple(f"R_{i}" for i in ORIGINS):
        raise ValueError("Missing control steps")
    for name,key in (("buffer-hold","A_451"),("stocked-hold","V_451")):
        file = root/"price_search_continuity"/f"{name}_trace.json"
        if digest(file)!=read(previous)["panels"][name]["sha256"]:
            raise ValueError("Mismatched A/V evidence")
        folder,logs,criteria = originals(root,runs,name,identity["binaries"]["buffer"])
        row = read(file)["rows"][0]
        if row["cycle"]!=451:
            raise ValueError("Shifted A/V")
        cases[key] = (folder/"state_450",logs[451][0],row["trace"],criteria["states"]["450"]["npz"])
    return stamp,cases,module


def open_case(root,tmp,threads,path,sha):
    global WORK
    WORK = None
    _worker_setup(threads)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    os.environ.pop("EM_PROFILE_BASKET",None)
    identity,module = credentials(root,tmp)
    if priority()!=64 or digest(path/"checkpoint_latest.npz")!=sha:
        raise ValueError("Worker source mismatch")
    e = load_checkpoint(path)
    c = e.config
    if ((c.population,c.goods,c.acquaintances,c.active_acquaintances,c.demand_candidates,c.supply_candidates)
            !=(10000,100,100,100,100,100) or not c.experimental_session_replan_after_trade):
        raise ValueError("Incomplete population")
    WORK = (threads,e,module)
    return dict(input=fingerprint(e.state),binaries=identity["binaries"],cycle=e.cycle,config=asdict(c))


def once(name,audit,expected,expected_trace,reference):
    threads,source,module = WORK
    if not name.endswith(str(threads)) or priority()!=64:
        raise ValueError("Wrong worker")
    e = clone(source)
    loads = []
    def use():
        loads.append(True)
        return module
    with ExitStack() as stack:
        if name.startswith("combo"):
            for m in MODULES:
                stack.enter_context(patch(f"emergent_money.{m}._load_native_search_module",use))
        if audit:
            snap,events = step(e,"optimized",threads)
            if hashlib.sha256(memoryview(events).cast("B")).hexdigest()!=expected_trace:
                raise ValueError(f"{name}: decision trace changed")
            times = None
        else:
            start = perf_counter()
            c0 = process_time()
            snap = e.step()
            cpu = process_time()-c0
            times = dict(wall=perf_counter()-start,cpu=cpu)
    actual = e._native_basket_execution
    if (actual["rayon_workers"]!=threads or actual["selected"]!="optimized" or not check_live(e)
            or bool(loads)!=name.startswith("combo") or not np.all(e.state.friend_id>=0)):
        raise ValueError(f"Different worker pool or library: {name}")
    report = _metrics_payload(snap,e)
    if report!=expected or len(report)!=78 or e.cycle!=source.cycle+1:
        raise ValueError(f"{name}: altered economic results")
    if len(list(array_fields(e.state)))!=71:
        raise ValueError("Changed state layout")
    health(e)
    other = repr((scalars(e.state),tuple(getattr(e,k) for k in COUNTERS),e.history[-1])).encode()
    signatures = dict(arrays=fingerprint(e.state),extra=hashlib.sha256(other).hexdigest())
    if reference and reference!=signatures:
        raise ValueError(f"{name}: different array bytes or counters")
    return signatures,times


def close_case():
    global WORK
    key = fingerprint(WORK[1].state)
    WORK = None
    return key


def panel(root,tmp,workers,case,identity):
    folder,logs,trace,sha = case
    # Synchronous .result() calls ensure a single worker pool is busy at a time.
    sources = [workers[i].submit(open_case,root,tmp,i,folder,sha).result() for i in SIZE]
    if sources[0]!=sources[1] or sources[0]["binaries"]!=identity["binaries"]:
        raise ValueError("Different initialization")
    signature = None
    rows = []
    for i in range(-2,TRIALS):
        timing = {}
        order_now = order(i)
        for k in order_now:
            proc = workers[int(k[-1])]
            signature,elapsed = proc.submit(once,k,i==-2,logs,trace,signature).result()
            timing[k] = elapsed
        if i==-1:
            warm = timing
        if i>=0:
            rows.append(dict(order=order_now,steps=timing))
        print(folder,i,"trace ok" if i==-2 else " ".join(f"{k}:{timing[k]['wall']:.3f}" for k in NAMES),flush=True)
    for i in SIZE:
        if workers[i].submit(close_case).result()!=sources[0]["input"]:
            raise ValueError("Altered source state")
    return dict(input=sources[0],arrays=71,counters=9,verified=signature,
                attempts=logs["proposed_trade_count"],settled=logs["accepted_trade_count"],
                warmup=warm,rows=rows,summary=stats(rows))


def run(root,runs,tmp):
    stamp,cases,_ = read_inputs(root,runs,tmp)
    base = root/"price_search_workers"
    base.mkdir(exist_ok=True,parents=True)
    panels = {}
    with ExitStack() as stack:
        workers = {w:stack.enter_context(ProcessPoolExecutor(max_workers=1,mp_context=mp.get_context("spawn"),
                   initializer=_worker_setup,initargs=(w,))) for w in SIZE}
        for label,case in cases.items():
            path = base/f"{label}.json"
            meta = dict(**stamp,step=case[1]["cycle"],trace_code=case[2],state_hash=case[3],
                        checkpoint=str(case[0]),meta_hash=digest(case[0]/"checkpoint_latest.json"))
            if path.exists():
                item = read(path)
            else:
                item = dict(stamp=meta,**panel(root,tmp,workers,case,stamp["identity"]))
                _atomic_write_json(path,item)
            if (item["stamp"]!=meta or stats(item["rows"])!=item["summary"]
                    or item["attempts"]!=case[1]["proposed_trade_count"]
                    or item["settled"]!=case[1]["accepted_trade_count"] or item["input"]["cycle"]+1!=meta["step"]
                    or item["input"]["binaries"]!=stamp["identity"]["binaries"] or item["arrays"]!=71
                    or not path.is_file() or digest(case[0]/"checkpoint_latest.npz")!=meta["state_hash"]):
                raise ValueError("Stale schedule or decisions")
            panels[label]=item
    data = {k:dict(hash=digest(base/f"{k}.json"),**p["summary"]) for k,p in panels.items()}
    joined = {k:stats([r for label,p in panels.items() if label.startswith(k) for r in p["rows"]])
              for k in ("","R","A","V")}
    joined["all"] = joined.pop("")
    _atomic_write_json(root/"price_search_workers.json",dict(stamp=stamp,panels=data,groups=joined,
                       attempts=sum(x["attempts"] for x in panels.values()),
                       settled=sum(x["settled"] for x in panels.values()),
                       scope="Clones isolated. Serial engine.step only. Counts once per state; four checked traces per state."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(opt.results,opt.runs,opt.tmp)
