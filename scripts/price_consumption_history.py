"""Separate high temporary consumption from sustained material welfare at the same identities."""
import argparse
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_price_continuation import join
from scripts.price_network_stats import compare, distribution


def longest(mask):
    """Longest continuous spell in this observation period, censored at either edge."""
    streak = np.zeros(mask.shape[1],int)
    maximum = streak.copy()
    for v in mask:
        streak = (streak+1)*v
        maximum = np.maximum(maximum,streak)
    return maximum


def time_statistics(data):
    x = np.asarray(data["mean"],dtype=float)
    fixed = data["fixed"]
    d = data["shortfall"]
    h,n = x.shape
    if (h%100 or n%10 or d.shape!=x.shape or fixed.shape!=x.shape or
            not all(np.isfinite(a).all() for a in (x,fixed,d)) or
            (x<=0).any() or (fixed<.99).any()):
        raise ValueError("Invalid or incomplete time panel")
    s = np.sort(x,axis=0)
    y = s.mean(axis=0)
    sums = y*h
    p = int(h*.1)
    one = h//100
    indicators = dict(arithmetic=y,log_equivalent=np.exp(np.log(x).mean(axis=0)),
                      harmonic=1./np.mean(1./x,axis=0),
                      median=(s[h//2-1]+s[h//2])*.5,
                      low=np.quantile(x,.10,axis=0),high=np.quantile(x,.90,axis=0),
                      trimmed_1=s[:-one].mean(axis=0),trimmed_10=s[:-p].mean(axis=0),
                      best_1_share=s[-one:].sum(axis=0)/sums,best_10_share=s[-p:].sum(axis=0)/sums,
                      fixed_mean=fixed.mean(axis=0),fixed_median=np.median(fixed,axis=0),
                      worse_than_two=(x<2).mean(axis=0),long_under_two=longest(x<2),
                      miss=(d>.01).mean(axis=0),long_miss=longest(d>.01),
                      deep=(d>.2).mean(axis=0),long_deep=longest(d>.2))
    for k in (10,50,100):
        z = x.reshape(h//k,k,n).mean(axis=1)
        indicators[f"min_{k}"] = z.min(axis=0)
        indicators[f"median_{k}"] = np.median(z,axis=0)
        indicators[f"max_{k}"] = z.max(axis=0)
    return indicators


def check_pair(left,right):
    if left.keys()!=right.keys() or any(v.shape!=right[k].shape for k,v in left.items()):
        raise ValueError("Mismatched panels")
    result = {}
    for key,a in left.items():
        b = right[key]
        result[key] = dict(left=distribution(a),right=distribution(b),
            higher=float((b>a).mean()),equal=float((b==a).mean()),
            lower=float((b<a).mean()),median_change=float(np.median(b-a)),
            rank=compare(a,b)["spearman"])
    high = right["arithmetic"]>left["arithmetic"]
    for k in ("median","log_equivalent","low","trimmed_10","fixed_mean"):
        result[k]["higher_arithmetic_but_lower_here"] = float(np.mean(high&(right[k]<left[k])))
    return result


def estimate(folders):
    import json
    a,b = [json.loads((d/"trial.json").read_bytes()) for d in folders]
    if (a["arm"]!="buffer-hold" or b["arm"]!="stocked-hold" or
            any(a[k]!=b[k] for k in ("start","end","native","seed")) or
            a["config"]["population"]!=b["config"]["population"]):
        raise ValueError("Use paired trial histories in the declared order")
    end = a["end"]
    windows = sorted({(101,end),(101,500),(end-499,end)} |
                     {(i,i+499) for i in range(501,end+1,500)})
    results = []
    for path in folders:
        data = join(path)[0]
        record = {}
        for start,last in windows:
            part = {k:v[start-1:last] for k,v in data.items()}
            record[f"{start}-{last}"] = time_statistics(part)
        results.append(record)
        del data
    return dict(order=[path.as_posix() for path in folders],seed=a["seed"],
                n=a["config"]["population"],proofs=[digest(d/"complete.json") for d in folders],
                comparisons={k:check_pair(results[0][k],results[1][k]) for k in results[0]})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",nargs=2,type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,dict(script=digest(Path(__file__)),**estimate(args.folders)))
