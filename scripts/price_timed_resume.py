"""Time one verified continuation, including the benchmark's untimed validation work."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from math import isfinite
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import run, scaled_config
from scripts.price_scale_panel import load
from scripts.run_stock_comparison import stock_config


def timing(rows):
    if not rows:
        return None
    data = np.asarray([r["total"] for r in rows], dtype=float)
    return dict(n=len(data), mean=float(data.mean()), median=median(data.tolist()),
                p90=float(np.quantile(data, .9)), maximum=float(data.max()),
                over_10=int((data>10.).sum()),
                **{k:sum(r[k] for r in rows)/len(data) for k in ("step", "report", "write")})


def account(old, new, elapsed):
    start, stop = old["periods"], new["periods"]
    if (len(old["samples"])!=start or len(new["samples"])!=stop or start>=stop
            or new["samples"][:start]!=old["samples"] or not isfinite(elapsed)
            or any(old[k]!=new[k] for k in ("native","keep","workers","priority","every","scope"))
            or stock_config(old["config"])!=stock_config(new["config"])):
        raise ValueError("Not a continuation of the same timed prefix")
    rows = new["samples"][start:]
    for i, row in enumerate(rows, start+1):
        if (row["cycle"]!=i or not row["live"]
                or row["saved"]!=(i%new["every"]==0 or i==stop)
                or not all(0<=row[k]<float("inf") for k in ("step","report","write","total"))
                or abs(row["total"]-row["step"]-row["report"]-row["write"])>1.e-6):
            raise ValueError(f"Inconsistent time sample at cycle {i}")
    measured = sum(r["total"] for r in rows)
    if elapsed < measured:
        raise ValueError("Elapsed time below included cycle times")
    return dict(first=start+1, last=stop, elapsed=elapsed,
                elapsed_per_cycle=elapsed/len(rows), measured=measured,
                outside_cycles=elapsed-measured, total=timing(rows),
                checkpoints=timing([r for r in rows if r["saved"]]),
                no_checkpoint=timing([r for r in rows if not r["saved"]]),
                copies=[i for i in new["keep"] if start<i<=stop],
                proposed=sum(r["proposed"] for r in rows), settled=sum(r["trades"] for r in rows))


def validate(trial, cfg, cycle, binary):
    if (cycle<=0 or cycle%5 or cycle!=trial["periods"]
            or trial["every"]!=5 or trial["workers"]!=8 or trial["priority"]!=64
            or trial["compressed"] or trial["live_requested"]!="1"
            or trial["native"]!=binary or stock_config(trial["config"])!=asdict(cfg)):
        raise ValueError("Unexpected checkpoint, decision path, binary or measurement range")


def resume(source, out, start, stop):
    if out.exists() or out.resolve().is_relative_to(Path("runs").resolve()):
        raise ValueError("Choose a new timing receipt outside the runs folder")
    if priority()!=64 or os.environ.get("EM_PRICE_LIVE")!="1":
        raise ValueError("Use Idle priority and live basket search")
    cfg = scaled_config(2039,"retail",10000,100,100)
    previous = load(source)[0]
    if stop<=start or stop%5:
        raise ValueError("End on a later regular checkpoint")
    validate(previous,cfg,start,digest(native_binary_path()))
    root = Path(previous["directory"])
    if (out.resolve().is_relative_to(root.resolve()) or
            any((root/f"state_{i}").exists() for i in previous["keep"] if start<i<=stop)):
        raise ValueError("Would overwrite an existing checkpoint or mix evidence with the run")
    prior = digest(source)
    begin = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    run(root,cfg,stop,5,8,source,True,previous["keep"])
    elapsed = perf_counter()-started
    end = datetime.now(timezone.utc).isoformat()
    current = load(source)[0]
    validate(current,cfg,stop,previous["native"])
    result = account(previous,current,elapsed)
    receipt = dict(**result,begin=begin,end=end,binary=current["native"],
                   sources={p:digest(Path(__file__).with_name(p)) for p in
                            ("measure_price_cycles.py","price_scale_panel.py",Path(__file__).name)},
                   before=prior,after=digest(source),
                   cycle_scope=current["scope"],
                   wall_scope="measure_price_cycles.run including resume, verification, extra copies, "
                              "summaries and hashes; excludes interpreter, external pre/post checks "
                              "and time between invocations.")
    _atomic_write_json(out,receipt)
    print(start+1,stop,"elapsed",round(elapsed,3),"included",round(result["measured"],3),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("experiment_results/price_target_fast.json"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--after",type=int,required=True)
    p.add_argument("--stop",type=int,required=True)
    args = p.parse_args()
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    os.environ.pop("EM_PROFILE_BASKET",None)
    with AwakeGuard():
        resume(args.source,args.out,args.after,args.stop)
