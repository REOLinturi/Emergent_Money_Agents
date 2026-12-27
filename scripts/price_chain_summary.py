"""Quantity-weighted totals and product-level cross-checks for physical delivery evidence."""
import argparse
import json
from pathlib import Path
import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_chain_routes import TASKS, CUTS
from scripts.price_chain_events import POLICIES


def div(x,y):
    return float(x/y) if y>0 else None


def reduce_goods(goods):
    def total(k,section=None):
        return sum((x[section] if section else x)[k] for x in goods)
    observed = total("traced")
    uptake = total("total")
    sources = {k:div(total(k),uptake) for k in ("own","unknown","unresolved_long","loop",
                                                 "own_shelf","direct","one","two","three_plus")}
    if uptake:
        np.testing.assert_allclose(sum(sources.values()),1.,rtol=1.e-9)
    mediated = observed-total("direct")
    routes = {k:div(total(k),observed) for k in ("direct","one","two","three_plus","legs",
                 "later_period","end_stock","any_payment","relay_payment",
                 "mixed","split","mixed_split","mixed_split_no_payment")}
    routes["any_intermediary"] = div(mediated,observed)
    for k in ("direct_outside","not_linked"):
        routes[k] = div(total(k,"origin"),observed)
        routes[k+"_of_mediated"] = div(total(k,"origin"),mediated)
    reach = [x["origin"]["max_reach"] for x in goods]
    record = dict(n=len(goods),traced=observed,consumed=uptake,sources=sources,routes=routes,
                  over_100=total("over_100","origin"),best=max(reach,default=0),
                  n_products_over100=sum(x>100 for x in reach))
    for k in CUTS:
        keys = [field for field in goods[0][k] if field not in ("people","recurring_people","example")]
        fields = {a:div(total(a,k),observed) for a in keys}
        if "fresh_volume" in keys:
            for tag in ("fresh_ends","fresh_full"):
                fields[tag+"_share"] = div(total(tag,k),total("fresh_volume",k))
        fields["full_of_all"] = div(total("full",k),uptake)
        fields["full_of_eligible"] = div(total("full",k),total("three_plus"))
        fields["ends_of_all"] = div(total("converge_diverge",k),uptake)
        fields["products_full"] = sum(x[k]["full"]>0 for x in goods)
        fields["products_ends"] = sum(x[k]["converge_diverge"]>0 for x in goods)
        for task in ("people","recurring_people"):
            if task in goods[0][k]:
                fields[task] = {t:sum(x[k][task][t] for x in goods) for t in TASKS}
        for f in ("collector","distributor","combined","full","converge_diverge"):
            shares = [g[k][f]/g["traced"] for g in goods if g["traced"]]
            fields["median_"+f] = float(np.median(shares)) if shares else None
        record[k] = fields
    return record


def summarize(path):
    item = json.loads(path.read_bytes())
    p,g,f = item["dimensions"]
    if g!=30:
        raise ValueError("This report uses a preregistered g0-g7 low-demand group for 30 goods")
    result = {k:item[k] for k in ("source","dimensions","first","sample","end","settled",
                                  "proposed","matched_cycles","verification")}
    result.update(sha=digest(path))
    for key in POLICIES:
        groups = {}
        for label in ("all","early","late"):
            data = item[key][label]
            if [x["good"] for x in data]!=list(range(g)):
                raise ValueError("Incomplete product list")
            group = {"total":data,"rare":data[:8],"middle":data[8:22],"common":data[22:]}
            groups[label] = {k:reduce_goods(v) for k,v in group.items()}
            if label=="all":
                groups[label]["products"] = [dict(g=x["good"],**reduce_goods([x]),
                                origin=x["origin"],output={k:z[x["good"]] for k,z in item["output"].items()})
                                                  for x in data]
        log = item[key]["balances"]
        groups["career"] = item[key]["career"]
        groups["error"] = log["max_err"]
        groups["rounding"] = float(np.asarray(log["by_good"])[:,5].sum())
        result[key] = groups
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    files = sorted(args.root.glob("*.json"))
    if not files:
        raise ValueError("Empty evidence folder")
    _atomic_write_json(args.out,dict(script=digest(Path(__file__)),
                                 windows={p.stem:summarize(p) for p in files}))
    # A serial queue can stop between groups, after the last atomic write.
    request = args.root / "PAUSE_AFTER_SUMMARY"
    if request.is_file():
        print(f"Saved {len(files)} windows to {args.out}; paused on {request}", flush=True)
        raise SystemExit(75)
