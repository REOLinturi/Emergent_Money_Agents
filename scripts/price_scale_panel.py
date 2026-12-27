"""Audit complete scale trials and common state prefixes, without rerunning decisions."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.compare_price_decisions import read
from scripts.run_stock_comparison import stock_config


def load(path):
    d = read(path)
    folder = Path(d["directory"])
    manifest = read(folder/"trial.json")
    if any(v!=d[k] for k,v in manifest.items()):
        raise ValueError(f"Trial metadata changed: {folder}")
    c = stock_config(d["config"])
    if (c["goods"]!=c["demand_candidates"] or c["goods"]!=c["supply_candidates"]
            or c["acquaintances"]!=c["active_acquaintances"]):
        raise ValueError("Requires all products and contacts")
    paths = dict(metrics="metrics.jsonl",times="timings.jsonl",
                 state="checkpoint_latest.npz",meta="checkpoint_latest.json")
    for k,rel in paths.items():
        if digest(folder/rel)!=d[k+"_sha256"]:
            raise ValueError(f"Different {rel}")
    start = read(folder/paths["meta"])
    if start["cycle"]!=d["periods"] or stock_config(start["config"])!=c:
        raise ValueError("Stale resume point")
    m,t = ([json.loads(row) for row in (folder/paths[k]).read_bytes().splitlines()]
           for k in ("metrics","times"))
    if not m or len(m)!=d["periods"] or t!=d["samples"] or len(t)!=len(m):
        raise ValueError("Incomplete trajectory")
    for i,(r,a) in enumerate(zip(m,t),1):
        if (r["cycle"]!=i or a["cycle"]!=i or r["accepted_trade_count"]!=a["trades"]
            or r["proposed_trade_count"]!=a["proposed"] or not a["live"]
            or not 0.<=a["known"]<=c["active_acquaintances"] or r.keys()!=m[0].keys()
            or any(not 0<=a[k]<float("inf") for k in ("total","step","report","write"))
            or abs(a["total"]-a["step"]-a["report"]-a["write"])>1.e-6
            or ((i==len(m) or not i%d["every"]) and not a["saved"])):
            raise ValueError(f"Inconsistent benchmark period {i}")
    return d,m,t


def compare_saved(left,right):
    a,b = (read(p/"checkpoint_latest.json") for p in (left,right))
    if (stock_config(a["config"])!=stock_config(b["config"])
            or any(a[k]!=b[k] for k in ("cycle","history","scalars"))):
        raise ValueError("Saved history, counters or configuration differ")
    paths = [p/"checkpoint_latest.npz" for p in (left,right)]
    with np.load(paths[0],allow_pickle=False) as x, np.load(paths[1],allow_pickle=False) as y:
        if set(x.files)!=set(y.files) or not x.files:
            raise ValueError("Different state fields")
        for key in x.files:
            u,v = x[key],y[key]
            if u.dtype!=v.dtype or not np.array_equal(u,v):
                raise ValueError(f"Different saved state: {key}")
        return dict(cycle=a["cycle"],arrays=len(x.files),equal=True,
                    hashes=[digest(path) for path in paths])


def summary(m,t,goal):
    secs = np.array([a["total"] for a in t])
    own = sum(r["production_time_value"] for r in m)
    fields = ("living_standard_mean","living_standard_median","living_standard_p10",
              "living_standard_gini","fixed_basket_living_standard_median",
              "production_total","accepted_trade_volume","accepted_trade_count",
              "value_weighted_rare_goods_monetary_share","rare_goods_exchange_media_share")
    return dict(first=m[0]["cycle"],last=m[-1]["cycle"],count=len(m),
        mean=float(secs.mean()),median=median(secs),p90=float(np.quantile(secs,.9)),
        maximum=max(secs),within_goal=int((secs<=goal).sum()),seconds=float(secs.sum()),
        saved=sum(a["saved"] for a in t),
        stages={k:sum(a[k] for a in t)/len(t) for k in ("step","report","write","known")},
        metrics={k:sum(a[k] for a in m)/len(m) for k in fields},
        tce_fraction=sum(r["tce_cost_in_time_total"] for r in m)/own if own else None,
        spoilage_fraction=sum(r["spoilage_cost_in_time_total"] for r in m)/own if own else None)


def periods(m,t,goal):
    starts = [0,5,15,30,40,50,100,150,200,250,300,400,450,500,700,900,1000,1500,2000]
    edges = [i for i in starts if 0<=i<len(t)]+[len(t)]
    return dict(total=summary(m,t,goal),
        last100=summary(m[-100:],t[-100:],goal),
        blocks=[summary(m[i:j],t[i:j],goal) for i,j in zip(edges,edges[1:])])


def common(left,right,goal):
    a,m0,t0 = left
    b,m1,t1 = right
    if (stock_config(a["config"])!=stock_config(b["config"])
            or any(a[k]!=b[k] for k in ("compressed","every","workers","priority","scope"))):
        raise ValueError("Different scale parameters or timing scope")
    n = min(len(m0),len(m1))
    for i in range(n):
        if m0[i]!=m1[i] or t0[i]["known"]!=t1[i]["known"]:
            raise ValueError(f"Changed outcome at {i+1}")
    states = {}
    for i in sorted(set(a["keep"]) & set(b["keep"])):
        if i<=n:
            r = compare_saved(*(Path(d["directory"])/f"state_{i}" for d in (a,b)))
            if r["cycle"]!=i:
                raise ValueError(f"Different replay point at {i}")
            states[i] = r
    if not states:
        raise ValueError("No matching complete state")
    if any(x["saved"]!=y["saved"] for x,y in zip(t0[:n],t1[:n],strict=True)):
        raise ValueError("Different write schedule in matched prefix")
    left_t,right_t = summary(m0[:n],t0[:n],goal),summary(m1[:n],t1[:n],goal)
    return dict(periods=n,fields=len(m0[0]),equal=True,states=states,
                previous=left_t,current=right_t,same_write_schedule=True,
                time_ratio=left_t["seconds"]/right_t["seconds"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path)
    p.add_argument("--current",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--goal",type=float,default=10.)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        trial,m,t = current = load(args.current)
        report = dict(script=digest(Path(__file__)),trial=digest(args.current),goal=args.goal,
            times=periods(m,t,args.goal),scope=trial["scope"],
            note="Single sequential runs, not paired timings. Equality of reports and retained states "
                 "is not an attempt log or evidence for general long-run behavior.")
        if args.previous:
            report.update(previous=digest(args.previous),comparison=common(load(args.previous),current,args.goal))
        _atomic_write_json(args.out,report)
        print(len(t),report["times"]["total"]["mean"],report["times"]["last100"]["mean"])
