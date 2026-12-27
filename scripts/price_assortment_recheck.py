"""Audit residual-vs-forward lot attribution on precisely the same 30-product trades."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_delivery import (FLOW, POLICIES, REACH, RULES, SEEDS, USES,
                                               evaluate, history, validate_control)
from scripts.price_assortment_routes import SCRIPTS, reconstruct, reference, settings
from scripts.price_chain_repeats import CHANNELS


def source_check(ticks, m):
    if ([r["cycle"] for r in ticks] != list(range(301,501)) or
            any(r["cells"]!=10000*m for r in ticks)):
        raise ValueError("Missing or repeated batch reconstruction")
    def report(rows):
        return dict(first=rows[0]["cycle"], last=rows[-1]["cycle"],
                    negative=sum(r["negative"] for r in rows),
                    ghost=sum(r["ghost"] for r in rows),
                    ghost_units=sum(r["ghost_units"] for r in rows),
                    negative_steps=sum(r["negative"]>0 for r in rows),
                    ghost_steps=sum(r["ghost"]>0 for r in rows),
                    refill_turns=sum(r["repeated"] for r in rows),
                    cells=sum(r["cells"] for r in rows),
                    minimum=min(r["minimum"] for r in rows),
                    maximum=max(r["maximum"] for r in rows))
    return dict(total=report(ticks), sample=report(ticks[150:]))


def changes(old, new):
    """Count interpretive differences as well as shifts in total shares."""
    if len(old) != len(new):
        raise ValueError("Different product samples")
    out = {}
    for key in (*FLOW, *USES, *REACH):
        x,y = (np.array([r[key] for r in group],float) for group in (old,new))
        d = y-x
        if not np.all(np.isfinite(d)):
            raise ValueError("Non-finite measurement")
        i = int(np.argmax(np.abs(d)))
        out[key] = dict(changed=int(np.count_nonzero(d)), above_1e_minus9=int(np.sum(np.abs(d)>1.e-9)),
                        absolute=float(abs(d[i])),maximum_at=i,old=float(x[i]),new=float(y[i]),
                        total_change=float(d.sum()))
    return out


def matching_pairs(old, new):
    def records(rows):
        result = {}
        for g, row in enumerate(rows):
            for name in CHANNELS:
                for e in row[name]["examples"]:
                    key = (g,name,e["sender"],e["receiver"],e["id"])
                    if key in result:
                        raise ValueError("Repeated pooled shipment")
                    result[key] = (e["past_common"],e["previous"],tuple(sorted(e["required"])))
        return result
    a,b = map(records,(old,new))
    return dict(original=len(a), current=len(b), unchanged=sum(a[k]==b[k] for k in a.keys()&b.keys()),
                lost=sorted(a.keys()-b.keys()), new=sorted(b.keys()-a.keys()),
                changed=sorted(k for k in a.keys()&b.keys() if a[k]!=b[k]))


def supply_changes(x,y):
    # All origins, then separately all sizes. One producer can serve several consumers.
    persons = ("people","active","outside","direct_only","indirect_only",
               "multiple","both","direct_users")
    groups = {}
    for size in x[0]:
        rows = {}
        for name in persons:
            a = [r[size][name] for r in x]
            b = [r[size][name] for r in y]
            d = np.subtract(b,a)
            # Quantile boundaries split ties fractionally between strata.
            rows[name] = dict(original=float(sum(a)), current=float(sum(b)),
                              maximum=float(np.max(np.abs(d))), changed=int(np.count_nonzero(d)))
        groups[size] = rows
    return groups


def comparison(prior, now, old, new):
    for k in ("settled","proposed","trace"):
        if old[k]!=new[k]:
            raise ValueError("Different set or order of transactions")
    tools = {}
    for p in POLICIES:
        a,b = old["books"][p], new["books"][p]
        rows = changes(a["goods"],b["goods"])
        group = {}
        for g in a["groups"]:
            x,y = a["groups"][g],b["groups"][g]
            group[g]={}
            for w in ("units","equal","cost","common_cost","common_basket"):
                group[g][w] = {k:y[w][k]-x[w][k] for k in x[w]}
        tools[p] = dict(deltas=group,products=rows,
                        parcels=[r["routes"][p]["parcels"] for r in (prior,now)],
                        suppliers=supply_changes(prior["suppliers"][p], now["suppliers"][p]))
    counts = []
    for g,(a,b) in enumerate(zip(prior["joint"],now["joint"],strict=True)):
        for role in CHANNELS:
            for scope,v in a[role]["counts"].items():
                for k,old_value in v.items():
                    new_value = b[role]["counts"][scope][k]
                    if k!="net" and new_value!=old_value:
                        counts.append(dict(good=g, role=role, scope=scope, metric=k,
                                           old=old_value, new=new_value))
    return dict(books=tools,attempts=old["proposed"],settled=old["settled"],
                same_attempts=old["trace"],joint_changed=counts,
                recurrence=matching_pairs(prior["joint"],now["joint"]))


def forward_only(base, dest, results, tmp):
    fp = settings(base,tmp)
    gate = results/"price_assortment_routes"/"30_2129_buffer-hold.json"
    old = json.loads(gate.read_bytes())
    if (fp["dimensions"] != [10000,30,100] or
            any(old["inputs"][k]!=fp[k] for k in ("native","scripts","executables")) or
            reference(old,results)!=old["compatibility"]):
        raise ValueError("No matching old attribution check")
    source = dest/f"30_{base.name}.json"
    if source.resolve()==gate.resolve():
        raise ValueError("Do not touch the archived gate")
    fp.update(gate=digest(gate),replay="forward-v1")
    if source.exists():
        rec = json.loads(source.read_bytes())
        if rec["inputs"]!=fp:
            raise ValueError(f"Different source {source}")
    else:
        with tempfile.TemporaryFile(dir=tmp) as archive, tempfile.TemporaryDirectory(dir=tmp) as scratch:
            e = load_checkpoint(base/"state_300")
            rec = dict(inputs=fp,**reconstruct(e,base,archive,tmp,Path(scratch),keep_original=False))
        source_check(rec["sources"],30)
        _atomic_write_json(source,rec)
    return rec,source


def study(out, results, narrow, wide, tmp):
    root = results/"price_assortment_routes"
    dest = results/"price_assortment_forward"
    dest.mkdir(parents=True,exist_ok=True)
    files = [results/"price_assortment_summary.json",results/"price_distribution.json"]
    meta,control = (json.loads(p.read_bytes()) for p in files)
    evidence = {k.as_posix():digest(k) for k in files}
    tests, check = {}, {}
    for s in SEEDS:
        cases = {}
        for arm in RULES:
            tag = f"{s}_{arm}"
            prior,p,signatures = history(meta,narrow/tag,root,results,s,arm,30)
            evidence.update(signatures)
            fresh,source = forward_only(narrow/tag,dest,results,tmp)
            evidence[source.as_posix()] = digest(source)
            if (prior["routes"]["verification"] != fresh["routes"]["verification"] or
                    prior["routes"]["output"] != fresh["routes"]["output"]):
                raise ValueError("Price decisions or observed output differed")
            cases[arm] = prior,fresh,p
            check["30_"+tag] = source_check(fresh["sources"],30)
            print(tag,"forward-only control verified",flush=True)
        reference_price = np.sqrt(cases[RULES[0]][2]*cases[RULES[1]][2])
        for arm,(prior,fresh,p) in cases.items():
            tag = f"{s}_{arm}"
            before = evaluate(prior,p,reference_price,30)
            validate_control(before,control,s,arm)
            after = evaluate(fresh,p,reference_price,30)
            tests[tag] = comparison(prior,fresh,before,after)
            print(tag,"comparison verified",flush=True)
    for s in SEEDS:
        for arm in RULES:
            tag = f"{s}_{arm}"
            large,_,signatures = history(meta,wide/tag,root,results,s,arm,100)
            evidence.update(signatures)
            check["100_"+tag] = source_check(large["sources"],100)
    code = {k:digest(Path(__file__).with_name(k)) for k in
            (*SCRIPTS,"price_assortment_delivery.py",Path(__file__).name)}
    _atomic_write_json(out,dict(inputs=evidence,methods=code,checks=check,narrow=tests))
    print(len(check),"complete physical histories",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        study(opt.out,opt.results,opt.narrow,opt.wide,opt.tmp)
