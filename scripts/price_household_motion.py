"""Descriptive within-household changes around promotions, not causal effects."""
import argparse
import json
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_household_panel import read_panel
from scripts.run_price_trials import configuration
from scripts.run_stock_comparison import stock_config
from dataclasses import asdict


def moving(x, n):
    total = np.cumsum(x,axis=0,dtype=np.float64)
    total[n:] -= total[:-n].copy()
    return total[n-1:]/n


def window(data, start=101, end=500, length=10):
    if start < 1 or length<2 or end-start+1 < 2*length:
        raise ValueError("Need adjacent, complete before/after windows")
    t,ls,miss,fixed = (data[k][start-1:end] for k in ("target","mean","shortfall","fixed"))
    if len(t)!=end-start+1 or (t<=0).any() or any(v.shape!=t.shape for v in (ls,miss,fixed)):
        raise ValueError("Invalid panel")
    people = t.shape[1]
    prev = slice(length-1,-length)
    now = slice(length,1-length)
    nxt = slice(length+1,None if length==2 else 2-length)
    change = t[now]/t[prev]
    b = moving(ls,length)
    before,after = b[:-length],b[length:]
    miss_after = moving(miss>.01,length)[length:]
    base_after = moving(fixed<.99,length)[length:]
    if after.shape!=change.shape:
        raise ValueError("Censoring mismatch")
    stats = {}
    groups = {
        "large_up": change>1.3, "small_up": (change>1.01)&(change<=1.3),
        "large_cut": change<.8, "other": (change>=.8)&(change<=1.01),
    }
    # Same person, same date; overlapping windows are correlated observations.
    result = dict(people=people, event_periods=change.shape[0], window=length,
                  start=start,end=end,cut_20=float((ls[1:]<.8*ls[:-1]).mean()),
                  sustained_20=float((after<.8*before).mean()),
                  sustained_affected=int((after<.8*before).any(axis=0).sum()),
                  median_smoothed=float(np.median(b,axis=1).mean()),
                  p10_smoothed=float(np.quantile(b,.1,axis=1).mean()),
                  gini_smoothed=float(np.mean((np.sort(b,axis=1)*(
                      (2*np.arange(people)+1-people)/people)).sum(axis=1)/b.sum(axis=1))))
    direct_down = t[nxt]<.8*t[now]
    events = dict(missed=miss[now]>.01,base_missed=fixed[now]<.99,next_cut=direct_down,
                  next_below_before=ls[nxt]<.99*ls[prev],gained=ls[now]>1.01*ls[prev],
                  consecutive_misses=(miss[now]>.01)&(miss[nxt]>.01),
                  under_twenty=after<.8*before,under_one=after<.99*before,
                  future_missed_share=miss_after,future_base_missed_share=base_after)
    for label,mask in groups.items():
        stats[label] = dict(n=int(mask.sum()),share=float(mask.mean()),
             affected=int(mask.any(axis=0).sum()),
             **{k:float(v[mask].mean()) if mask.any() else None for k,v in events.items()})
    if sum(v["n"] for v in stats.values())!=change.size:
        raise ValueError("Non-exclusive event categories")
    return dict(result,events=stats)


def inspect(root, seed, arm):
    folder = root/f"{seed}_{arm}"
    path = folder/"verified.json"
    manifest = json.loads(path.read_bytes())
    cfg = configuration(seed,arm)
    if stock_config(manifest["config"])!=asdict(cfg) or manifest["cycles"]!=500:
        raise ValueError("Incomplete trajectory or configuration mismatch")
    a = read_panel(folder,manifest["outcomes"],500,cfg.population)
    return dict(journal=digest(path),windows={i:window(a,length=i) for i in [3,10,25]})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    report = dict(script=digest(Path(__file__)),seeds=args.seeds,arms=args.arms,trials={},
                  note="Window before ends t-1; window after starts t. No pooling or inference from overlapping dates.")
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                result = inspect(args.root,seed,arm)
                report["trials"][f"{seed}_{arm}"] = result
                r = result["windows"][10]
                print(seed,arm,*(round(r[k],4) for k in ("cut_20","sustained_20","p10_smoothed","gini_smoothed")))
    _atomic_write_json(args.out,report)
