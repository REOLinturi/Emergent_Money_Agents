"""Descriptive market drawdowns and same-person outcomes, never policy inputs."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_price_trials import load_series
from scripts.price_household_panel import read_panel
from scripts.run_price_trials import configuration
from scripts.run_stock_comparison import stock_config


def episodes(x):
    """From each high to the first full recovery. No nested counting during a drawdown."""
    x = np.asarray(x,dtype=float)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all() or np.min(x)<=0:
        raise ValueError("Need one positive trajectory")
    result = []
    peak = low = 0
    for i in range(1,len(x)):
        if x[i]>=x[peak]:
            if low>peak:
                result.append((peak,low,i))
            peak = low = i
        elif x[i]<x[low]:
            low = i
    if low>peak:
        result.append((peak,low,None))
    return result


def same_people(before,after):
    if (before.ndim!=1 or after.shape!=before.shape or np.min(before)<=0
            or not np.isfinite(before).all() or not np.isfinite(after).all()):
        raise ValueError("Need two complete comparable household windows")
    ratio = after/before
    order = np.argsort(before,kind="stable")
    groups = {}
    for i,bucket in enumerate(np.array_split(order,5),1):
        if len(bucket):
            v = ratio[bucket]
            groups[i] = dict(mean=float(v.mean()),median=float(np.median(v)),
                             fell5=float((v<=.95).mean()),fell20=float((v<=.8).mean()))
    return dict(n=len(ratio),fell5=float((ratio<=.95).mean()),fell20=float((ratio<=.8).mean()),
                better5=float((ratio>=1.05).mean()),median=float(np.median(ratio)),
                before=float(before.mean()),after=float(after.mean()),quintiles=groups)


def trial(data,metrics,start=101,width=10,offset=0):
    """A window is disjoint from all others under the same phase convention."""
    first = start-1+offset
    n = (len(data["mean"])-first)//width
    if start<1 or width<1 or n<2 or not 0<=offset<width:
        raise ValueError("Invalid period definition")
    def blocks(v):
        x = v[first:first+width*n]
        return x.reshape(n,width,*v.shape[1:]).mean(axis=1,dtype=float)
    values = blocks(data["mean"])
    x = values.mean(axis=1)
    fixed = blocks(data["fixed"])
    stats = dict(living_mean=x,median=np.median(values,axis=1),p10=np.quantile(values,.1,axis=1),
                 fixed_mean=fixed.mean(axis=1),fixed_median=np.median(fixed,axis=1),
                 unmet=blocks(data["shortfall"]>.01).mean(axis=1),
                 basic=blocks(data["fixed"]<.99).mean(axis=1))
    v = np.sort(values,axis=1)
    pop = v.shape[1]
    stats["gini"] = (v*((2*np.arange(1,pop+1)-pop-1)/pop)).sum(axis=1)/v.sum(axis=1)
    for k in ("production_total","accepted_trade_volume","accepted_trade_count","stock_total",
              "value_weighted_rare_goods_monetary_share","rare_goods_exchange_media_share",
              "price_average","production_time_value","tce_cost_in_time_total","spoilage_cost_in_time_total"):
        stats[k] = blocks(metrics[k])
    for key in ("tce","spoilage"):
        stats[key] = stats[key+"_cost_in_time_total"]/stats["production_time_value"]
    def point(i):
        if i is None:
            return None
        return dict(start=first+1+width*i,end=first+width*(i+1),
                    **{k:float(v[i]) for k,v in stats.items()})
    result = []
    for high,low,back in episodes(x):
        entry = dict(peak=point(high),trough=point(low),recovery=point(back),drop=float(1.-x[low]/x[high]),
                     resumed=back is not None,peak_to_low=(low-high)*width,
                     peak_to_return=(back-high)*width if back is not None else None,
                     elapsed=(n-1-high)*width if back is None else (back-high)*width)
        entry["people"] = same_people(values[high],values[low])
        for key in ("production_total","accepted_trade_volume","accepted_trade_count","median","p10"):
            entry[key+"_drop"] = float(1.-stats[key][low]/stats[key][high])
        if back is not None:
            entry["return_vs_peak"] = same_people(values[high],values[back])
        result.append(entry)
    worst = max(result,key=lambda r:r["drop"]) if result else None
    def counts(tol):
        selected = [z for z in result if z["drop"]+1.e-12>=tol]
        broad = [z for z in selected if z["people"]["fell5"]>=.5]
        paired = [z for z in broad if z["production_total_drop"]>0 and z["accepted_trade_volume_drop"]>0]
        return dict(drops=len(selected),recovered=sum(r["resumed"] for r in selected),
                    broad=len(broad),production_and_trade=len(paired),
                    joint_recovered=sum(r["resumed"] for r in paired))
    fall = values[1:]<=.95*values[:-1]
    return dict(width=width,offset=offset,blocks=n,first=point(0),last=point(n-1),
                counts={p:counts(p/100) for p in (5,10,20)},worst=worst,
                broad_step_share=float((fall.mean(axis=1)>=.5).mean()),events=result)


def distribution(data, start=101, end=500, edge=100):
    """Distinguish a rank on a particular date from the same person over time."""
    if start < 1 or edge < 1 or end-start+1 < 2*edge:
        raise ValueError("Need two distinct cohort windows")
    x, fixed, gap = (data[k][start-1:end] for k in ("mean","fixed","shortfall"))
    if (x.ndim!=2 or len(x)!=end-start+1 or x.shape[1]<10 or x.shape[1]%10 or
            not (x.shape==fixed.shape==gap.shape) or (x<=0).any() or
            not all(np.isfinite(v).all() for v in (x,fixed,gap))):
        raise ValueError("Need complete panels with equal size tenths")
    n = x.shape[1]
    total = x.sum(axis=1)
    daily = np.sort(x,axis=1).reshape(len(x),10,n//10).mean(axis=-1)
    def gini(x):
        return float(np.sum(np.sort(x)*((2*np.arange(n)+1-n)/n))/x.sum())
    per_person = x.mean(axis=0)
    long_run = np.sort(per_person).reshape(10,n//10).mean(axis=-1)
    before, after = x[:edge].mean(axis=0), x[-edge:].mean(axis=0)
    def groups(y):
        order = np.argsort(y,kind="stable")
        divisors = np.arange(n//10,n,n//10)
        boundary_ties = int((y[order[divisors]]==y[order[divisors-1]]).sum())
        return order.reshape(10,n//10),boundary_ties
    initial, left = groups(before)
    final, right = groups(after)
    last_rank = np.empty(n,dtype=int)
    last_rank[final] = np.arange(10)[:,None]
    transitions = np.array([np.bincount(last_rank[ids],minlength=10) for ids in initial])
    if not ((transitions.sum(axis=1)==n//10).all() and (transitions.sum(axis=0)==n//10).all()):
        raise ValueError("Transition accounting failed")
    cohorts = []
    for ids,row in zip(initial,transitions):
        cohorts.append(dict(before=float(before[ids].mean()),after=float(after[ids].mean()),
            fell20=float((after[ids] < .8*before[ids]).mean()),
            missed=float((gap[-edge:,ids]>.01).mean()),
            fixed=float(fixed[-edge:,ids].mean()),counts=row.tolist()))
    np.testing.assert_allclose([daily.mean(),long_run.mean()],x.mean(),rtol=1.e-6)
    return dict(start=start,end=end,edge=edge,n=n,boundary_ties=[left,right],
                mean=float(x.mean()),daily=daily.mean(axis=0).tolist(),
                daily_top_share=float(np.mean(daily[:,-1]*(n//10)/total)),
                long=long_run.tolist(),long_gini=gini(per_person),
                long_top_share=float(long_run[-1]/long_run.sum()),
                median_over_people=float(np.median(per_person)),
                p10_over_people=float(np.quantile(per_person,.10)),
                cohorts=cohorts,lagged_same_decile=float(np.trace(transitions)/n),
                lost20=float((after < .8*before).mean()),
                below_two=float((per_person<2.).mean()))


def audit(folder,cfg):
    v = folder/"verified.json"
    manifest = json.loads(v.read_bytes())
    if stock_config(manifest["config"])!=asdict(cfg) or manifest["cycles"]!=500:
        raise ValueError("Incomplete trajectory")
    if manifest["metrics_sha256"]!=digest(folder/"metrics.jsonl"):
        raise ValueError("Different journal")
    panel = read_panel(folder,manifest["outcomes"],500,cfg.population)
    metrics = load_series(folder/"metrics.jsonl",500)
    base = trial(panel,metrics)
    phases = {}
    for w in (5,10,20):
        for offset in (0,w//2):
            v1 = base if (w,offset)==(10,0) else trial(panel,metrics,width=w,offset=offset)
            phases[f"{w}_{offset}"] = dict(groups=v1["blocks"],counts=v1["counts"],
                broad_step_share=v1["broad_step_share"],
                worst=v1["worst"]["drop"] if v1["worst"] else 0.)
    return dict(source=digest(v),base=base,phases=phases,distribution=distribution(panel))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    report = dict(script=digest(Path(__file__)),arms=args.arms,seeds=args.seeds,trials={},
                  note="Non-overlapping blocks from period 101, no nested episodes. Recovery is a "
                  "return to peak mean, not recovery of every person. Groups assigned at the peak "
                  "are subject to regression to the mean. Different block conventions overlap. "
                  "Daily deciles re-rank every period, long deciles rank the personal mean. "
                  "Cohorts track 101-200 to 401-500, stable ID ties; counts are destination ranks.")
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                item = audit(args.root/f"{seed}_{arm}", configuration(seed,arm))
                report["trials"][f"{seed}_{arm}"] = item
                w = item["base"]["worst"]
                print(seed,arm,round(w["drop"],4) if w else 0.,item["base"]["counts"][10],flush=True)
        _atomic_write_json(args.out,report)
