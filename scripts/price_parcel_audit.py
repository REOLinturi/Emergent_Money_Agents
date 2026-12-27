"""Did physical roundoff and separate production fills change substantive attributions?"""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_assortment_delivery import RULES, SEEDS, POLICIES, FLOW, USES, evaluate, history
from scripts.price_assortment_recheck import comparison, source_check


def balances(trace, m):
    """Report arithmetic residuals, not transactions, production, TCE or spoilage."""
    readings = source_check(trace["sources"],m)
    for book in POLICIES:
        b = trace["routes"][book]["balances"]
        a = np.asarray(b["by_good"])
        if (b["lifo"]!=(book=="lifo") or a.shape!=(m,12) or not np.isfinite(a).all()
                or np.any(a<0.) or any(not 0<=b[k]<np.inf for k in
                ("max_err","adjustments","added","depleted","largest","discarded"))):
            raise ValueError("Invalid parcel evidence")
        supply = a[:,0]+a[:,1]
        loss = a[:,2]+a[:,3]+a[:,4]+a[:,6]
        if np.any(np.abs(supply+a[:,5]-loss)>1.e-7+1.e-9*(supply+a[:,5])):
            raise ValueError("Per-good balance failed")
        fill = a[:,5].sum()
        affected = b["added"]+b["discarded"]+fill
        readings[book] = dict(opening=float(a[:,0].sum()),produced=float(a[:,1].sum()),
                              total=float(supply.sum()),missing_fill=float(fill),
                              abs_touched=float(affected), max_cell=b["max_err"],
                              relative=float(affected/supply.sum()),
                              **{k:b[k] for k in ("adjustments","added","depleted","largest","discarded")})
    return readings


def group_impact(trials):
    """Maximum absolute share shifts with their denominators and location."""
    score = {}
    def take(name, value, **where):
        if not np.isfinite(value):
            raise ValueError("Non-finite change")
        if name not in score or abs(value)>score[name]["maximum"]:
            score[name]=dict(maximum=abs(value),change=value,**where)
    for tag,rec in sorted(trials.items()):
        for book,item in rec["books"].items():
            for kind,values in item["deltas"].items():
                for w,row in values.items():
                    for k,v in row.items():
                        key = "share" if k in FLOW or k in USES else k
                        take("pooled_"+key,v,trial=tag,book=book,group=kind,weight=w,name_of_field=k)
            for k,change in item["products"].items():
                key = "share" if k in FLOW or k in USES else k
                take("individual_"+key,change["new"]-change["old"],trial=tag,book=book,
                     good=change["maximum_at"],name_of_field=k)
            for cohort,changes in item["suppliers"].items():
                for k,v in changes.items():
                    take("supplier_size",v["maximum"],trial=tag,book=book,cohort=cohort,name_of_field=k)
    return score


def run(root):
    path = root/"price_assortment_routes"
    files = [root/f"price_assortment_{k}.json" for k in ("summary","recheck","delivery")]
    meta,ctrl,delivery = (json.loads(f.read_bytes()) for f in files)
    evidence = {f.as_posix():digest(f) for f in files}
    tests = ctrl["narrow"]
    checks = {}
    if (delivery["macro"]!=digest(files[0])
            or any(digest(Path(f))!=v for d in (ctrl,delivery) for f,v in d["inputs"].items())
            or any(digest(Path(__file__).with_name(k))!=v for d in (ctrl,delivery) for k,v in d["methods"].items())):
        raise ValueError("Stale experiment evidence")
    prices,packages = {},{}
    for s in SEEDS:
        for arm in RULES:
            tag = f"{s}_{arm}"
            base = Path(meta["pairs"][arm][str(s)]["100"]["source"])
            wide,p,_ = history(meta,base,path,root,s,arm,100)
            if s==2129:
                prices[arm]=p
                packages[arm]=wide
            for m,source in ((100,path),(30,root/"price_assortment_forward")):
                k = f"{m}_{tag}"
                f=source/(k+".json")
                if digest(f)!=ctrl["inputs"][f.as_posix()]:
                    raise ValueError("Different chronological source")
                trace = wide if m==100 else json.loads(f.read_bytes())
                checks[k]=balances(trace,m)
                if checks[k]["total"]!=ctrl["checks"][k]["total"]:
                    raise ValueError("Unmatched physical summary")
    prev=path/"100_2129_buffer-hold_prior_balancing.json"
    archived=json.loads(prev.read_bytes())
    # This first verified history is the sole full-size case predating reconciliation.
    current=packages["buffer-hold"]
    if (any(archived["inputs"][k]!=current["inputs"][k] for k in
            ("native","history","dimensions","start","late_start","end"))
            or archived["routes"]["output"]!=current["routes"]["output"]
            or archived["sources"]!=current["sources"]):
        raise ValueError("Original ledger has different economic data")
    evidence[prev.as_posix()]=digest(prev)
    shared=np.sqrt(prices[RULES[0]]*prices[RULES[1]])
    x,y=[evaluate(raw,prices["buffer-hold"],shared,100) for raw in (archived,current)]
    if y!=delivery["results"]["buffer-hold"]["2129"]["100"]:
        raise ValueError("Cannot reproduce delivery report")
    study=comparison(archived,current,x,y)
    return dict(inputs=evidence,methods={f:digest(Path(__file__).with_name(f))
                                         for f in (Path(__file__).name,"price_assortment_recheck.py",
                                                   "price_lot_rounding.patch")},
                checks=checks,large=study,prior_30=group_impact(tests),
                prior_100=group_impact({"2129_buffer-hold":study}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    opt=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(opt.out,run(opt.results))
