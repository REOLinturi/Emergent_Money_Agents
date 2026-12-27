"""Bounded full-cycle scaling trial with real price history and restart checks."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields, health_checks, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority
from scripts.run_price_trials import ARMS, configuration, journal_rows
from scripts.run_stock_comparison import stock_config


def scaled_config(seed, arm, population, goods, friends):
    if population <= friends:
        raise ValueError("Need distinct partners other than the agent")
    return replace(configuration(seed,arm), population=population, goods=goods,
                   demand_candidates=goods, supply_candidates=goods,
                   acquaintances=friends, active_acquaintances=friends)


def verify_checkpoint(engine, folder):
    other = load_checkpoint(folder)
    if other.cycle != engine.cycle or other.config != engine.config or other.history != engine.history:
        raise ValueError("Checkpoint metadata or history differs")
    before = dict(array_fields(engine.state))
    after = dict(array_fields(other.state))
    if after.keys() != before.keys():
        raise ValueError("Checkpoint arrays differ")
    for key, x in before.items():
        y = after[key]
        if x.dtype != y.dtype or not np.array_equal(x, y):
            raise ValueError(f"Different field on resume: {key}")
    return len(before)


def summary(rows):
    if not rows:
        raise ValueError("No complete cycles")
    sections = {}
    for first, last in [(1,len(rows)),(max(1,len(rows)-9),len(rows)),(6,len(rows)),(16,len(rows)),
                        (51,len(rows)), (101,len(rows))]:
        if first > last:
            continue
        subset = rows[first-1:last]
        stats = sections[f"{first}-{last}"] = {}
        for key in ("step", "report", "write", "total", "trades", "proposed", "known"):
            values = [r[key] for r in subset]
            stats[key] = dict(mean=sum(values)/len(values), median=median(values),
                              minimum=min(values), maximum=max(values))
    return sections


def resume_trial(folder, cfg, cycles, manifest, out, *, recover):
    """Check a committed prefix; replay complete, untimed tail pairs without replacing them."""
    prior = json.loads((folder/"trial.json").read_bytes())
    prior["config"] = stock_config(prior["config"])
    if manifest != prior:
        raise ValueError("Not the same scaling trial")
    last = json.loads(out.read_bytes())
    if (Path(last["directory"]).resolve()!=folder.resolve()
            or last["state_sha256"]!=digest(folder/"checkpoint_latest.npz")
            or last["meta_sha256"]!=digest(folder/"checkpoint_latest.json")):
        raise ValueError("Changed benchmark state on resume")
    engine = load_checkpoint(folder)
    if engine.config!=cfg or last["periods"]!=engine.cycle:
        raise ValueError("Different checkpoint configuration or cycle")
    n = engine.cycle
    metrics, times = [folder/p for p in ("metrics.jsonl","timings.jsonl")]
    previous, rows = (journal_rows(file,cycles) for file in (metrics,times))
    if (len(rows)!=len(previous) or len(rows)<n or (len(rows)>n and cycles<=len(rows)) or
            (len(rows)>n and (not recover or len(rows)-n>=manifest["every"]))):
        raise ValueError("Checkpoint and journals must agree before resume")
    for path, key in [(metrics,"metrics"),(times,"times")]:
        prefix = b"".join(path.read_bytes().splitlines(keepends=True)[:n])
        if hashlib.sha256(prefix).hexdigest()!=last[key+"_sha256"]:
            raise ValueError(f"Different {key} prefix")
    if last["samples"] != rows[:n]:
        raise ValueError("Different timing samples")
    for payload, sample in zip(previous[n:],rows[n:],strict=True):
        step = engine.step()
        current = _metrics_payload(step,engine)
        if current!=payload or not valid_tail(engine,step,sample,manifest):
            raise ValueError(f"Different journal after replay at {engine.cycle}")
    if len(rows)>n:
        print("Verified original records without retiming",n+1,len(rows),flush=True)
    return engine,rows


def valid_tail(engine, step, sample, manifest):
    details = engine._native_basket_execution
    return (not sample["saved"] and engine.cycle%manifest["every"]!=0
            and details["selected"]=="optimized" and details["rayon_workers"]==manifest["workers"]
            and sample["trades"]==step.accepted_trade_count and sample["proposed"]==step.proposed_trade_count
            and sample["known"]==float(np.mean((engine.state.friend_id>=0).sum(axis=1)))
            and sample["live"]==check_live(engine)
            and all(0<=sample[k]<float("inf") for k in ("step","report","write","total"))
            and abs(sample["total"]-sample["step"]-sample["report"]-sample["write"])<1.e-6)


def run(folder, cfg, cycles, interval, workers, out, resume, keep=(), *, recover=False):
    keep = sorted(set(keep))
    if any(n <= 0 or n % interval for n in keep):
        raise ValueError("Keep only regularly scheduled checkpoints")
    manifest = dict(config=asdict(cfg), native=digest(native_binary_path()), workers=workers,
                    live_requested=os.environ.get("EM_PRICE_LIVE"),
                    priority=priority(), every=interval, compressed=False, keep=keep,
                    scope="Total includes engine.step, metrics payload, journal flush and scheduled state writes. "
                          "Excludes verification, extra replay copies, summaries, timing log, trial metadata, "
                          "initialization and restarts.")
    metadata = folder/"trial.json"
    metrics_path, times_path = folder/"metrics.jsonl", folder/"timings.jsonl"
    if resume or recover:
        engine,rows = resume_trial(folder,cfg,cycles,manifest,out,recover=recover)
    else:
        folder.mkdir(parents=True,exist_ok=False)
        _atomic_write_json(metadata,manifest)
        engine = SimulationEngine.create(cfg)
        rows = []

    with metrics_path.open("a",encoding="utf-8") as metrics, times_path.open("a",encoding="utf-8") as times:
        for i in range(engine.cycle+1,cycles+1):
            t0 = perf_counter()
            snap = engine.step()
            t1 = perf_counter()
            payload = _metrics_payload(snap,engine)
            metrics.write(json.dumps(payload,allow_nan=False)+"\n")
            metrics.flush()
            t2 = perf_counter()
            save = i % interval == 0 or i == cycles
            if save:
                save_checkpoint(engine, folder, compressed=False)
            t3 = perf_counter()
            details = engine._native_basket_execution
            if details["selected"] != "optimized" or details["rayon_workers"] != workers:
                raise ValueError("Unexpected search path")
            state = engine.state
            retail = state.role == 11
            if ((state.purchase_price[retail]>=state.sales_price[retail]).any()
                    or np.min(state.stock)<0 or not np.isfinite(state.stock).all()):
                raise ValueError(f"Invalid stock or merchant reservation price in period {i}")
            row = dict(cycle=i, step=t1-t0, report=t2-t1, write=t3-t2, total=t3-t0, live=check_live(engine),
                       proposed=snap.proposed_trade_count, trades=snap.accepted_trade_count,
                       known=float(np.mean((state.friend_id >= 0).sum(axis=1))),
                       prep=getattr(engine,"_price_pipeline_stats",None), saved=save)
            rows.append(row)
            times.write(json.dumps(row,allow_nan=False)+"\n")
            times.flush()
            if save:
                health = health_checks(engine)
                if health["nonfinite_fields"]:
                    raise ValueError(health)
                check = verify_checkpoint(engine,folder)
                if i in keep:
                    copy = folder/f"state_{i}"
                    save_checkpoint(engine,copy,compressed=False)
                    verify_checkpoint(engine,copy)
                _atomic_write_json(out,dict(**manifest, directory=str(folder), periods=i,
                    timings=summary(rows), samples=rows, health=health, arrays_reloaded=check,
                    metrics_sha256=digest(metrics_path),times_sha256=digest(times_path),
                    meta_sha256=digest(folder/"checkpoint_latest.json"),
                    state_sha256=digest(folder/"checkpoint_latest.npz")))
                print(i, "step",round(row["step"],3), "write",round(row["write"],3),
                      "trades",row["trades"],"median LS",round(payload["living_standard_median"],3),
                      flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,default=2039)
    p.add_argument("--population",type=int,default=10000)
    p.add_argument("--goods",type=int,default=100)
    p.add_argument("--friends",type=int,default=100)
    p.add_argument("--cycles",type=int,required=True)
    p.add_argument("--checkpoint-every",type=int,default=5)
    p.add_argument("--keep",type=int,nargs="+",default=[],
                   help="Also retain these scheduled states outside timing for paired replays")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--recover",action="store_true",
                      help="Recheck matching complete log pairs after the last published checkpoint")
    p.add_argument("--workers",type=int,default=8)
    args = p.parse_args()
    if min(args.cycles,args.checkpoint_every,args.workers) < 1:
        p.error("Expected positive counts")
    _worker_setup(args.workers)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    os.environ.pop("EM_PROFILE_BASKET", None)
    cfg = scaled_config(args.seed,args.arm,args.population,args.goods,args.friends)
    with AwakeGuard():
        run(args.folder,cfg,args.cycles,args.checkpoint_every,args.workers,args.out,args.resume,args.keep,
            recover=args.recover)
