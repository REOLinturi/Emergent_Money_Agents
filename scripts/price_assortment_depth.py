"""Separate depth, role recognition and durable links before interpreting assembly."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_delivery import POLICIES as BOOKS, RULES, SEEDS, history
from scripts.price_assortment_summary import categories, ratio
from scripts.price_collection_prediction import (MODELS, ROLES, association, losses, predict,
                                                   signed_contrast)


def partition(left,right):
    """Split a share difference into length vs. role, invariant to the order of factors."""
    x,y = left["depth"],right["depth"]
    a,b = left["conditional"],right["conditional"]
    change = right["share"]-left["share"]
    if a is None or b is None:
        return dict(change=change,length=None,role=None)
    length = (y-x)*(a+b)/2
    role = (b-a)*(x+y)/2
    if not np.isclose(change,length+role,rtol=0.,atol=1.e-11):
        raise ValueError("Non-additive decomposition")
    return dict(change=change,length=length,role=role)


def split_row(pick, a, b):
    parts = partition(a,b)
    return dict(**pick, change=parts["change"], length=parts["length"], role_effect=parts["role"])


def read_row(g,raw,role,eff):
    before, after = raw["early"], raw["late"]
    x = raw["strict"][role]
    a,b,deep,same = (x[k] for k in ("early","late","eligible","matched_link"))
    values = np.asarray([before,after,a,b,deep,same,x["expected_link"],x["matched_triad"],
                         x["established_link"],x["matched_link_no_pay"],eff])
    # Zero eligible/recognized mass is valid. Zero external consumption is not
    # a zero incidence observation in the within-product regression.
    if (not np.isfinite(values).all() or np.min(values)<0 or min(before,after,eff)<=0
            or a>before*(1.+1.e-9) or deep>after*(1.+1.e-9) or b>deep*(1.+1.e-9)
            or max(same,x["expected_link"],x["established_link"])>b*(1.+1.e-9)
            or same>x["established_link"]*(1.+1.e-9)
            or max(x["matched_triad"],x["matched_link_no_pay"])>same*(1.+1.e-9)):
        raise ValueError(f"Unmatched eligibility, prior buyer or role for g{g}")
    return dict(good=g, earlier=before, total=after, role_early=a, role_late=b, deep=deep,
                familiar=x["established_link"], repeat=same, novel=b-x["established_link"],
                reference=x["expected_link"], triad=x["matched_triad"],
                repeated_no_payment=x["matched_link_no_pay"],eff=float(eff))


def pack(rows,equal):
    """With equal weights, divide each commodity by its own total *before* pooling."""
    if not rows:
        raise ValueError("Empty group")
    sizes = np.asarray([r["total"] for r in rows],float)
    denom = np.ones(len(sizes)) / sizes if equal else np.ones(len(sizes))

    def share(k):
        return float(denom @ [r[k] for r in rows]/(denom @ sizes))

    depth,role,prior,same,expected,matched,no_pay = [share(k) for k in
        ("deep","role_late","familiar","repeat","reference","triad","repeated_no_payment")]
    return dict(n=len(rows),depth=depth,share=role,conditional=ratio(role,depth),
                familiar=ratio(prior,role), recurrent=ratio(same,role),reference=ratio(expected,role),
                triad=ratio(matched,role),recurrent_mass=same,without_payment=ratio(no_pay,role),
                goods_with_depth=sum(r["deep"]>0 for r in rows),
                goods_with_role=sum(r["role_late"]>0 for r in rows),
                goods_with_repeat=sum(r["repeat"]>0 for r in rows))


def fold(rows,key):
    """One seed split: only first-window features are supplied for the test seed."""
    eff = np.array([r["eff"] for r in rows])
    old = np.array([r["role_early"]/r["earlier"] for r in rows])
    outcome = np.array([r[key]/r["total"] for r in rows])
    return eff,old,outcome


def fit(first, second, metadata, primary):
    if (len(first)!=len(second) or
            any([r["good"] for r in items]!=list(range(len(items))) for items in (first,second))):
        raise ValueError("Need identically aligned product panels")
    left,right = [fold(rows,primary) for rows in (first,second)]
    scores,detail = [], []
    for i, (train, test) in enumerate(((right,left),(left,right))):
        effective, earlier, actual = test
        forecasts,ranks = predict(train,(effective,earlier))
        info = dict(**metadata, outcome=primary, train=SEEDS[1-i], test=SEEDS[i])
        scores.append(dict(**info,rank=ranks, rho=association(effective,actual),
                           rho_good=association(np.arange(len(actual)),actual),
                           positive=int((actual>0.).sum()),**losses(forecasts,actual)))
        for g in range(len(actual)):
            detail.append(dict(**info,good=g,early_eff=float(effective[g]),
                               earlier=float(earlier[g]),actual=float(actual[g]),
                               **{k:float(forecasts[k][g]) for k in MODELS}))
    return scores,detail,dict(**metadata,outcome=primary,**signed_contrast(left,right))


def earlier_producers(folder,m):
    path = folder/"rows_475.json"
    d = json.loads((folder/"complete.json").read_bytes())
    if d["blocks"]["475"][path.name]!=digest(path):
        raise ValueError("Changed early production")
    rows = json.loads(path.read_bytes())
    eff = np.array([r["products"]["effective"] for r in rows])
    if (eff.shape!=(25,m) or not np.isfinite(eff).all() or np.min(eff)<=0.
            or np.max(eff)>10_000.00001 or [r["cycle"] for r in rows]!=list(range(451,476))):
        raise ValueError("Invalid production interval")
    return eff.mean(axis=0)


def study(results, small, wide):
    index = results/"price_assortment_summary.json"
    routes = results/"price_assortment_delivery.json"
    meta,report = [json.loads(p.read_bytes()) for p in (index,routes)]
    if (digest(index)!=report["macro"] or
            any(digest(Path(p))!=v for p,v in report["inputs"].items()) or
            any(digest(Path(__file__).with_name(k))!=v
                for file in (meta,report) for k,v in file["methods"].items())):
        raise ValueError("Unmatched production, route evidence or analysis")
    cells,panels = {},[]
    for name in RULES:
        for seed in SEEDS:
            for m,root in ((30,small),(100,wide)):
                folder = root/f"{seed}_{name}"
                record,_,_ = history(meta,folder,results/"price_assortment_routes",results,seed,name,m)
                early = earlier_producers(folder,m)
                for order in BOOKS:
                    for role in ROLES:
                        rows = [read_row(g,r["repeat"],role,early[g])
                                for g,r in enumerate(record["channels"][order])]
                        cells[m,name,order,role,seed] = rows
                        for kind,idx in categories(m).items():
                            for equal in (False,True):
                                panels.append(dict(goods=m,arm=name,book=order,role=role,
                                                   seed=seed,group=kind,weight="equal" if equal else "units",
                                                   **pack([rows[k] for k in idx],equal)))
    scores,detail,contrasts,splits = [],[],[],[]
    for name in RULES:
        for order in BOOKS:
            for role in ROLES:
                head = dict(arm=name,book=order,role=role)
                for m in (30,100):
                    both = [cells[m,name,order,role,s] for s in SEEDS]
                    for primary in ("role_late","repeat"):
                        models,points,paired = fit(*both,dict(goods=m,**head),primary)
                        scores.extend(models)
                        detail.extend(points)
                        contrasts.append(paired)
                for s in SEEDS:
                    for key in categories(30):
                        for weight in ("units","equal"):
                            pick = dict(**head,seed=s,weight=weight,group=key)
                            a,b = sorted((p for p in panels if all(p[k]==v for k,v in pick.items())),
                                         key=lambda p:p["goods"])
                            splits.append(split_row(pick,a,b))
    sources = {f:digest(Path(__file__).with_name(f)) for f in
               (Path(__file__).name,"price_collection_prediction.py","price_assortment_delivery.py",
                "price_network_stats.py")}
    return dict(inputs={p.name:digest(p) for p in (index,routes)},scripts=sources,
                panels=panels,splits=splits,forecasts=scores,seed_contrasts=contrasts),detail


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        data,eval_rows = study(opt.results,opt.narrow,opt.wide)
        target = opt.out.with_suffix(".csv")
        with target.open("w",encoding="utf-8",newline="") as output:
            writer=csv.DictWriter(output,fieldnames=eval_rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(eval_rows)
        _atomic_write_json(opt.out.with_suffix(".json"),dict(**data,rows=len(eval_rows),predicted=digest(target)))
        print(len(eval_rows),"predictions;",len(data["splits"]),"decompositions")
