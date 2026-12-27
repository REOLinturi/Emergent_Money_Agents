"""An accounting identity for the change in the private-value share of direct payments."""
import argparse
from math import comb
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_local_money import observations, PAIRS, summarize, write_csv
from scripts.price_verified import read

EFFECTS = ("count","mix","batch","valuation")
TERMS = tuple(f"{group}_{term}" for group in ("rare","common") for term in EFFECTS)


def decompose(values):
    """Mean marginal difference over all replacement orders, via exact subset weights."""
    grid = np.asarray(values,dtype=float)
    if grid.ndim!=1 or grid.size<2 or grid.size & (grid.size-1) or not np.isfinite(grid).all():
        raise ValueError("Missing or undefined combination")
    n = grid.size.bit_length()-1
    effects = np.zeros(n)
    for mask,f in enumerate(grid[:-1]):
        weight = 1./(n*comb(n-1,mask.bit_count()))
        for i in range(n):
            key = 1<<i
            if not (mask & key):
                effects[i] += (grid[mask|key]-f)*weight
    if not np.isclose(effects.sum(),grid[-1]-grid[0],rtol=1.e-10,atol=1.e-12):
        raise ValueError("Unassigned change")
    return effects


def factors(pay,paid,value):
    """Two rows per factor. Hold an unobserved quote and quantity at their one observed value."""
    if (pay.ndim!=2 or len(pay)!=2 or not pay.shape[1] or
            any(t.shape!=pay.shape or not np.isfinite(t).all() or np.any(t<0) or
                np.any((t>0)!=(pay>0)) for t in (pay,paid,value))):
        raise ValueError("Incompatible payments, gross quantity and own valuation")
    n = pay.sum(axis=1)
    if np.any(n<=0):
        raise ValueError("Empty group")
    mix = pay/n[:,None]
    sizes = np.divide(paid,pay,out=np.zeros_like(paid,dtype=float),where=pay>0)
    prices = np.divide(value,paid,out=np.zeros_like(paid,dtype=float),where=paid>0)
    for v in (sizes,prices):
        v[0] = np.where(pay[0]>0,v[0],v[1])
        v[1] = np.where(pay[1]>0,v[1],v[0])
    combinations = np.asarray([n[i&1]*np.sum(mix[(i>>1)&1]*sizes[(i>>2)&1]*prices[(i>>3)&1])
                               for i in range(16)])
    np.testing.assert_allclose(combinations[[0,-1]],value.sum(axis=1),rtol=1.e-12,atol=1.e-10)
    detail = dict(added=int(((pay[0]==0)&(pay[1]>0)).sum()),removed=int(((pay[1]==0)&(pay[0]>0)).sum()),
                  n=n.tolist(),value=value.sum(axis=1).tolist(),per_trade=(value.sum(axis=1)/n).tolist())
    return combinations,detail


def contributions(pay,paid,value,cut=25):
    """Decompose fraction R / (R + C), not a change in nominal prices or welfare."""
    if not 0<cut<pay.shape[1]:
        raise ValueError("Empty complement")
    rare,a = factors(pay[:,:cut],paid[:,:cut],value[:,:cut])
    common,b = factors(pay[:,cut:],paid[:,cut:],value[:,cut:])
    grid = (rare[None,:]/(rare[None,:]+common[:,None])).ravel()
    effects = decompose(grid)
    result = dict(zip(TERMS,effects.tolist(),strict=True))
    for k,i,j in (("rare",0,4),("common",4,8)):
        result[k] = float(sum(effects[i:j]))
    for i,k in enumerate(EFFECTS):
        result[k] = float(effects[i]+effects[i+4])
    result.update(old=float(grid[0]),new=float(grid[-1]),difference=float(grid[-1]-grid[0]),
                  added=a["added"]+b["added"],removed=a["removed"]+b["removed"])
    for k,z in (("rare",a),("common",b)):
        for label in ("n","value","per_trade"):
            result[k+"_"+label+"_change"] = z[label][1]/z[label][0]-1.
    return result


def compare(daily, events, phases):
    if not events:
        raise ValueError("Need verified dates")
    rows = []
    summary = {}
    for start,end in PAIRS:
        group = []
        for i,e in enumerate(events,1):
            a,b = (int(e[k]["last"]) for k in (start,end))
            if a<110 or b>100+len(daily["pay"]) or b<=a or a%10 or b%10:
                raise ValueError("Wrong block")
            vals = [np.stack([daily[f][k-110:k-100].sum(axis=0) for k in (a,b)])
                    for f in ("pay","paid","pay_value")]
            result = contributions(*vals)
            for k,side in ((a,"old"),(b,"new")):
                if not np.isclose(result[side],phases[str(k)]["rare"]["shares"]["pay_value"],
                                  rtol=1.e-12,atol=1.e-14):
                    raise ValueError("Published payment split changed")
            row = dict(number=i,start=start,end=end,first=a,last=b,**result)
            rows.append(row)
            group.append(row)
        def sta(field):
            return summarize([r[field] for r in group])
        info = {k:sta(k) for k in (*EFFECTS,*TERMS,"rare","common","difference",
                                   "rare_n_change","rare_value_change","rare_per_trade_change",
                                   "common_n_change","common_value_change","common_per_trade_change")}
        factors_all = np.array([[r[k] for k in EFFECTS] for r in group])
        info["largest_abs"] = dict(zip(EFFECTS,np.bincount(np.argmax(abs(factors_all),axis=1),
                                                           minlength=len(EFFECTS)).tolist(),strict=True))
        info["higher_value_fewer_rare_payments"] = sum(r["rare_n_change"]<0<r["rare_value_change"] for r in group)
        info["more_share_fewer_rare_payments"] = sum(r["rare_n_change"]<0<r["difference"] for r in group)
        info["missing_group_days"] = sum(r["added"]+r["removed"]>0 for r in group)
        summary[f"{start}_{end}"] = info
    return rows,summary


def run(root):
    file = root/"price_local_money.json"
    d = read(file)
    daily, _, events, counts, stamps = observations(root)
    if (d["inputs"]!=stamps or counts!=d["counts"]
            or any(digest(root/k)!=h for k,h in d["tables"].items())):
        raise ValueError("Source or method changed")
    rows,summary = compare(daily,events,d["phases"])
    path = root/"price_payment_factors.csv"
    code = write_csv(path,rows)
    _atomic_write_json(path.with_suffix(".json"),dict(inputs=stamps,source=digest(file),csv=code,
                      method=digest(Path(__file__)),summary=summary))
    for k in ("difference",*EFFECTS):
        r = summary["peak_bottom"][k]
        print(k, r["up"], "positive; mean pp",r["mean"]*100)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(opt.results)
