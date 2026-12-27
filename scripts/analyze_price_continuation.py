"""Join a verified prefix and a continuation, never rebase its population or price weights."""
import argparse
import json
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_price_trials import aggregate
from scripts.continue_price_network import verified_states, schedule
from scripts.price_breadth import trial, distribution
from scripts.price_household_panel import read_panel
from scripts.price_network_stats import compare, distribution as describe, corr, ranks


def join(folder):
    m = json.loads((folder/"trial.json").read_bytes())
    status = verified_states(folder,m)
    n = m["config"]["population"]
    start,end = m["start"],m["end"]
    if status["cycles"]!=end:
        raise ValueError("Incomplete continuation")
    metrics,prices,products = [],[],[]
    logs = {"mean":[],"target":[],"fixed":[]}
    accounts = {k:[] for k in ("income","assets","production","skill","equal_units")}
    if start:
        src = Path(m["source"])
        v = json.loads((src/"verified.json").read_bytes())
        if digest(src/"verified.json")!=m["original"] or v["binary"]!=m["native"]:
            raise ValueError("Earlier trajectory changed")
        panels = read_panel(src,v["outcomes"],start,n)
        for k in logs:
            logs[k].append(panels[k])
        for k,rows in [("metrics",metrics),("prices",prices)]:
            p = src/f"{k}.jsonl"
            if digest(p)!=v[k+"_sha256"]:
                raise ValueError("Changed prefix")
            rows.extend(json.loads(row) for row in p.read_bytes().splitlines())
        if len(metrics)!=start or len(prices)!=start:
            raise ValueError("Wrong length")
    for step in schedule(start,end):
        with np.load(folder/f"block_{step}.npz") as data:
            for k in logs:
                logs[k].append(data["living" if k=="mean" else k])
            for k in accounts:
                accounts[k].append(data[k])
        for row in json.loads((folder/f"rows_{step}.json").read_bytes()):
            metrics.append(row["metrics"])
            prices.append(dict(cycle=row["cycle"],**row["prices"]))
            products.append(row["products"])
    for seq in (metrics,prices):
        if [r["cycle"] for r in seq]!=list(range(1,end+1)):
            raise ValueError("Unexpected cycle sequence")
    data = {k:np.concatenate(v) for k,v in logs.items()}
    for k,v in data.items():
        if v.shape!=(end,n) or not np.isfinite(v).all():
            raise ValueError(f"Bad panel: {k}")
    data["shortfall"] = (1.-data["mean"]/data["target"]).clip(min=0.)
    accounts = {k:np.concatenate(v) for k,v in accounts.items()}
    if not all(v.shape==(end-start,n) and np.isfinite(v).all() for v in accounts.values()):
        raise ValueError("Bad household accounts")
    def columns(rows):
        return {k:np.array([r[k] for r in rows],dtype=float) for k in rows[-1]}
    series,pay,goods = map(columns,(metrics,prices,products))
    np.testing.assert_allclose(series["living_standard_mean"],data["mean"].mean(axis=1),rtol=3e-6)
    np.testing.assert_array_equal(series["accepted_trade_count"],pay["trades"])
    np.testing.assert_array_equal(goods["pay"].sum(axis=1),pay["consume"][start:])
    np.testing.assert_allclose(goods["output"].sum(axis=1),series["production_total"][start:],rtol=3.e-6)
    return data,series,pay,goods,accounts,start,end


def section(data,series,pay,begin,end,substart,goods,accounts):
    selection = slice(begin-1,end)
    r = aggregate(series,pay,begin,end)
    r.update(mean=float(data["mean"][selection].mean()),median=float(np.median(data["mean"][selection],axis=1).mean()),
             fixed=float(np.median(data["fixed"][selection],axis=1).mean()),
             p10=float(np.quantile(data["mean"][selection],.1,axis=1).mean()),
             misses=float((data["shortfall"][selection]>.01).mean()),
             under=float((data["fixed"][selection]<.99).mean()),
             deep=float((data["shortfall"][selection]>.2).mean()),
             gini=float(series["living_standard_gini"][selection].mean()),
             pooled_tce=float(series["tce_cost_in_time_total"][selection].sum()/
                              series["production_time_value"][selection].sum()),
             pooled_spoil=float(series["spoilage_cost_in_time_total"][selection].sum()/
                                series["production_time_value"][selection].sum()))
    if begin>substart:
        sub = slice(begin-substart-1,end-substart)
        v = data["mean"][selection].mean(axis=0)
        r["products"] = {k:x[sub].mean(axis=0).tolist() for k,x in goods.items() if k!="top"}
        r["products"]["different_leaders"] = [len(np.unique(z)) for z in goods["top"][sub].T]
        r["accounts"] = {}
        for k,x in accounts.items():
            score = x[sub].mean(axis=0)
            r["accounts"][k] = dict(**describe(score),rank_ls=corr(ranks(score),ranks(v)),
                                    single_negative=float((x[sub]<0).mean()))
    return r


def audit(folder):
    data,s,p,g,accounts,start,end = join(folder)
    if end<300:
        raise ValueError("Short trajectory")
    record = dict(folder=str(folder),cycles=end,source=digest(folder/"complete.json"),
                  settled=int(p["trades"].sum()),negative=int(p["negative"].sum()),
                  max_loss=float(p["loss_max"].max()),sections={})
    spans = {(1,100),(101,end),(end-99,end)}
    spans.update((i,min(i+499,end)) for i in range(501,end+1,500))
    spans.add((101,min(500,end)))
    for i,j in sorted(spans):
        record["sections"][f"{i}-{j}"] = section(data,s,p,i,j,start,g,accounts)
    record["distribution"] = distribution(data,end=end)
    if end-start>=200:
        q = slice(0,100)
        record["account_change"] = {k:compare(v[q].mean(axis=0),v[-100:].mean(axis=0))
                                    for k,v in accounts.items()}
    base = trial(data,s)
    record["cycles10"] = dict(base,events=[v for v in base["events"] if v["drop"]>=.05])
    record["phases"] = {}
    for w in [5,10,20]:
        for offset in (0,w//2):
            v = trial(data,s,width=w,offset=offset)
            record["phases"][f"{w}_{offset}"] = dict(counts=v["counts"],worst=(v["worst"] or {}).get("drop"))
    return record


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        reports = {f.name:audit(f) for f in args.folders}
        if len(reports)!=len(args.folders):
            raise ValueError("Use unique trial names")
        _atomic_write_json(args.out,dict(script=digest(Path(__file__)),reports=reports))
