"""Crossed initial conditions, order reversal and strictly lagged network prediction."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_network_metrics import exposure, ties, tiegroups
from scripts.price_network_stats import compare, corr, distribution, factors, heldout, ranks, tails
from scripts.run_price_network import PAIRS, POLICIES, WINDOWS, committed, cases, cutoffs

FIELDS = ("living","fixed","income","equal_units","assets","production","skill","retail","volume")
FUTURES = ((101,200),(401,500))
TARGETS = ("living","income","equal_units")


def combine_edges(parts):
    pairs,back = np.unique(np.concatenate([a for a,_ in parts]),return_inverse=True)
    return pairs,np.bincount(back,weights=np.concatenate([b for _,b in parts]))


def collect(folder,case,mirror):
    m = json.loads((folder/"trial.json").read_bytes())
    if m["case"]!=asdict(case) or m["reverse"]!=mirror or m["end"]!=500:
        raise ValueError(f"Wrong trial {folder}")
    meta = committed(folder,m)
    if meta["cycles"]!=500:
        raise ValueError(f"Not finished {folder}")
    summary,parts,friendships,talent = {},{}, {},None
    checks = dict(confirmed=meta["reference_length"],transactions=0,max_error_fraction=0.,
                  native=m["native"],manifest=digest(folder/"complete.json"))
    for first,last in WINDOWS:
        panels = {k:[] for k in FIELDS}
        edges = []
        cursor = first
        for b in cutoffs(last):
            if b<first:
                continue
            with np.load(folder/f"block_{b}.npz") as block:
                for key in FIELDS:
                    z = block[key]
                    if z.shape!=(b-cursor+1,m["configuration"]["population"]) or not np.isfinite(z).all():
                        raise ValueError("Incomplete panel")
                    panels[key].append(z)
                if last<=100:
                    edges.append((block["edges"],block["weights"]))
                if b in (40,100):
                    if talent is not None:
                        np.testing.assert_array_equal(talent,block["talent"])
                    talent = block["talent"].astype(float)
                    friendships[b] = block["friends"]
            rows = json.loads((folder/f"rows_{b}.json").read_bytes())
            if [r["cycle"] for r in rows]!=list(range(cursor,b+1)):
                raise ValueError("Missing or repeated period")
            cursor = b+1
            checks["max_error_fraction"] = max(checks["max_error_fraction"],
                                              max(r["checks"]["max_error_fraction"] for r in rows))
            checks["transactions"] += sum(r["metrics"]["accepted_trade_count"] for r in rows)
            for key,metric in (("living","living_standard_mean"),("volume","accepted_trade_count")):
                aggregated = panels[key][-1].mean(axis=1) if key=="living" else panels[key][-1].sum(axis=1)/2.
                np.testing.assert_allclose(aggregated,[r["metrics"][metric] for r in rows],rtol=3e-6,atol=1e-6)
        if cursor!=last+1:
            raise ValueError("Window mismatch")
        if edges:
            parts[last] = combine_edges(edges)
        summary[last] = {k:np.concatenate(v).mean(axis=0,dtype=float) for k,v in panels.items()}
    return summary,parts,friendships,talent,checks


def position(y,skill):
    n = len(y)
    order = np.arange(n)*5//n
    quintile = np.eye(5)[order][:,1:]
    design = np.column_stack((np.ones(n),quintile,skill))
    coef = np.linalg.lstsq(design,y,rcond=1.e-9)[0]
    return dict(raw=float(y[order==4].mean()-y[order==0].mean()),adjusted=float(coef[4]))


def earlier_ties(n,ids,w,initial,score):
    traded = ties(n,ids,w,initial)
    if score is not None:
        for key in ("living","income"):
            y = score[key]
            traded["peer_"+key] = tiegroups(n,ids,w,ranks(y))
            traded["top_"+key] = tiegroups(n,ids,w,tails(-y))
    return traded


def covariates(case,summary,edges,skill):
    n = len(skill)
    group = np.arange(n)*5//n
    info = dict(innate=np.column_stack((skill,np.eye(5)[group][:,1:])))
    raw = exposure(skill,case.early,40)
    info["invitations"] = np.column_stack(list(raw.values()))
    info["previous"] = np.column_stack([ranks(summary[t][name]) for t in (40,100)
                      for name in ("living","income","equal_units","production","skill","assets","retail")])
    earlier = {t:earlier_ties(n,*edges[t],skill,None if t==40 else summary[40]) for t in (40,100)}
    for t in earlier:
        np.testing.assert_allclose(earlier[t]["trades"],summary[t]["volume"]*(40 if t==40 else 60))
    for level,keys in (("size",("partners","trades","inactive")),
                       ("mix",("direct","complement")),("bridging",("closure","redundancy"))):
        info[level] = np.column_stack([ranks(a[k]) for a in earlier.values() for k in keys])
    info["partners"] = np.column_stack([ranks(earlier[100][k]) for k in
            ("peer_living","peer_income","top_living","top_income")])
    return info,earlier[100]


def enrich(case,root,mirror=False):
    s,p,f,skill,checks = collect(root/case.name,case,mirror)
    info,network = covariates(case,s,p,skill) if not mirror else (None,None)
    windows = {}
    for last,values in s.items():
        by_metric = {k:distribution(v) for k,v in values.items()}
        for key in TARGETS:
            by_metric[key]["position"] = position(ranks(values[key]),skill)
        by_metric["living"]["log_position"] = position(np.log(values["living"]),skill)
        by_metric["income_living"] = corr(ranks(values["income"]),ranks(values["living"]))
        if last in f:
            a = f[last]
            seen = a>=0
            idx,col = np.nonzero(seen)
            n = len(skill)
            keys = np.sort(idx*n+a[idx,col])
            reciprocals = np.bincount(idx[np.isin(a[idx,col].astype(np.int64)*n+idx,keys)],minlength=n)
            by_metric["network"] = {k:dict(mean=float(x.mean()),**position(x,skill)) for k,x in (
                    ("active",seen.sum(axis=1)),("reciprocal",reciprocals))}
        windows[str(last)] = by_metric
    measures = {k:compare(s[200][k],s[500][k]) for k in FIELDS}
    result = dict(checks=checks,windows=windows,within=measures)
    if network is not None:
        result["lagged"] = {}
        for _,last in FUTURES:
            result["lagged"][str(last)] = {k:{name:corr(ranks(var),ranks(s[last][k]))
                          for name,var in network.items()} for k in TARGETS}
    return result,s,info,skill


def run(root,mirrors):
    report = dict(files={f:digest(Path(__file__).with_name(f)) for f in (
                      "analyze_price_network.py","price_network_metrics.py","price_network_stats.py")},
                  trials={},groups={},forecast={},mirror={})
    for arm in POLICIES:
        models = {(t,k):[] for _,t in FUTURES for k in TARGETS}
        for seed in PAIRS:
            group = cases([seed],[arm])
            records = []
            for case in group:
                print(case.name,flush=True)
                evidence,summary,explain,talent = enrich(case,root)
                records.append((summary,talent))
                report["trials"][case.name] = evidence
                for (last,key),rows in models.items():
                    rows.append((seed[0],case.name,explain,summary[last][key]))
            for i,j in ((0,1),(2,3)):
                np.testing.assert_array_equal(records[i][1],records[j][1])
            group_name = f"{arm}_{seed[0]}"
            report["groups"][group_name] = {str(t):{
                k:factors([row[t][k] for row,_ in records]) for k in FIELDS} for _,t in WINDOWS}
            if mirrors:
                case = group[0]
                mirror,ls,_,skill = enrich(case,mirrors,True)
                base,normal_skill = records[0]
                np.testing.assert_array_equal(skill,normal_skill)
                mirror["versus_normal"] = {str(t):{k:compare(base[t][k],ls[t][k])
                                            for k in FIELDS} for _,t in WINDOWS}
                report["mirror"][case.name] = mirror
        for (t,k),panel in models.items():
            report["forecast"][f"{arm}_{t}_{k}"] = heldout(panel)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/price_network"))
    p.add_argument("--mirrors",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,run(args.root,args.mirrors))
