"""Descriptive decomposition of population differences and of changes over time."""
import argparse
import json
from pathlib import Path
import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest

# These fields use traced outside consumption as denominator, not all consumption.
FIELDS = ("any_intermediary not_linked three_plus combined collector distributor mixed split "
          "mixed_split full channel_full channel_loose farm_hub farm_hub_mixed farm_hub_batch "
          "collector_wholesale collector_trade_joint dual_source dual_via "
          "relaxed_farm_hub relaxed_collector_wholesale relaxed_collector_trade_joint "
          "forward_three_weight forward_eff_weight").split()
ALL = ("at_least_2 mediated_of_all own unknown returned").split()
GROUPS = {"all":range(30),"rare":range(8),"middle":range(8,22),"common":range(22,30)}


def decompose(a,b,x,y):
    """The arithmetic midpoint splits interactions symmetrically. No causal inference."""
    a,b,x,y = (np.asarray(z,dtype=float) for z in (a,b,x,y))
    if (a.shape!=b.shape or a.shape!=x.shape or a.shape!=y.shape or x.ndim!=1 or
            not np.isfinite([a,b,x,y]).all() or min(a.min(),b.min())<=0):
        raise ValueError("Missing or undefined product rates")
    a,b = a/a.sum(),b/b.sum()
    delta = y-x
    within = (a+b)*delta/2.
    composition = (x+y)*(b-a)/2.
    low,high = float(a@x),float(b@y)
    np.testing.assert_allclose(within.sum()+composition.sum(),high-low,atol=1.e-12)
    return dict(first=low,second=high,change=high-low,within=float(within.sum()),
                mix=float(composition.sum()),equal=float(delta.mean()),median=float(np.median(delta)),
                higher=int((delta>1.e-10).sum()),lower=int((delta< -1.e-10).sum()),
                flat=int((np.abs(delta)<=1.e-10).sum()),
                within_by_good=within.tolist(),mix_by_good=composition.tolist())


def compare(a,b,region):
    out = {}
    take = GROUPS[region]
    for denom,fields in (("total",ALL),("traced",FIELDS)):
        def col(group,key):
            return [group[f"g{i}"][key] for i in take]
        for field in fields:
            item = decompose(col(a,denom),col(b,denom),col(a,field),col(b,field))
            np.testing.assert_allclose([a[region][field],b[region][field]],
                                      [item["first"],item["second"]],atol=1.e-10)
            out[field] = item
    return out


def pooled(sides):
    if set(sides)!={"fifo","lifo"}:
        raise ValueError("Both conventions required")
    result = {}
    for region in GROUPS:
        left,right = [book[region] for book in sides.values()]
        result[region] = {}
        for k in left:
            rates = (left[k],right[k])
            z = {key:np.mean([x[key] for x in rates],axis=0).tolist() for key in left[k]}
            for key in ("first","second","change","within","mix"):
                z[key+"_range"] = [fn(x[key] for x in rates) for fn in (min,max)]
            result[region][k] = z
    return result


def compare_data(rows):
    panels = {}
    for row in rows:
        key = tuple(row[k] for k in ("population","policy","seed","sample","end","order"))
        panel = panels.setdefault(key,{})
        if row["group"] in panel:
            raise ValueError("Ambiguous window")
        panel[row["group"]] = row
    if not panels or any(len(v)!=34 for v in panels.values()):
        raise ValueError("Missing products")
    comparisons = {}
    for (n,p,s,first,end,order),left in sorted(panels.items()):
        following = sorted((i,j) for m,q,t,i,j,b in panels if
                           (m,q,t,b)==(n,p,s,order) and i>end and j-i==end-first)
        candidates = []
        if n==3000 and (10000,p,s,first,end,order) in panels:
            candidates.append(("scale",10000,p,first,end))
        for q in {"buffer-hold":("pause-hold","stocked-hold"),
                  "pause-hold":("stocked-hold",)}.get(p,()):
            if (n,q,s,first,end,order) in panels:
                candidates.append(("rule",n,q,first,end))
        if following:
            candidates.append(("next",n,p,*following[0]))
            if len(following)>1:
                candidates.append(("last",n,p,*following[-1]))
        for label,m,q,i,j in candidates:
            right = panels[m,q,s,i,j,order]
            name = p if p==q else f"{p}_vs_{q}"
            key = f"{label}_{name}_{s}_{n}_{first}_{end}_{m}_{i}_{j}"
            pair = comparisons.setdefault(key,dict(kind=label,policy=p,second_policy=q,seed=s,
                                                  first=[n,first,end],second=[m,i,j],books={}))
            pair["books"][order] = {r:compare(left,right,r) for r in GROUPS}
    for v in comparisons.values():
        v["averages"] = pooled(v["books"])
    return comparisons


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    pairs = compare_data(json.loads(args.source.read_bytes())["detail"])
    _atomic_write_json(args.out,dict(pairs=pairs,source=digest(args.source),script=digest(Path(__file__))))
    print(len(pairs),"paired comparisons",sum(x["kind"]=="scale" for x in pairs.values()),"size pairs")
