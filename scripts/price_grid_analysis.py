"""Cross population and catalogue size, leaving price, seed and search fixed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_price_continuation import join
from scripts.analyze_price_trials import load_series
from scripts.continue_price_network import schedule, verified_states
from scripts.price_assortment_summary import phase_keys
from scripts.price_breadth import trial
from scripts.price_matched_scale import PERIODS, measure, interval, audit_loss
from scripts.price_pause_comparison import separation
from scripts.run_price_assortment import signature
from scripts.run_price_grid import (NEW, RULE, SEEDS, END, RESTARTS, METHODS, verify_existing,
                                    config, source)

DIMENSIONS = ((3000,30),(10000,30),(3000,100),(10000,100))
CONTRASTS = ("AP","PV","AV")
MEASURES = ("living_standard_median","living_standard_p10","living_standard_mean",
            "fixed_basket_living_standard_median","living_standard_gini","missed","deep","tce",
            "spoil","rare_pay","rare_paid","diverse_if_rare","diverse_if_other","per_capita_trades")
SCRIPTS = (*METHODS, Path(__file__).name, "price_breadth.py", "analyze_price_continuation.py",
           "analyze_price_trials.py", "price_assortment_summary.py", "price_pause_comparison.py")


def design(cells):
    """Keep both conditional comparisons; do not assume there is no interaction."""
    if set(cells) != set(DIMENSIONS) or not np.isfinite(list(cells.values())).all():
        raise ValueError("Requires all four scales")
    a,b,c,d = [cells[s] for s in DIMENSIONS]
    result = dict(pop_at_30=b-a, pop_at_100=d-c, goods_at_3k=c-a, goods_at_10k=d-b,
                  interaction=(d-c)-(b-a))
    np.testing.assert_allclose(result["interaction"], result["goods_at_10k"]-result["goods_at_3k"],
                               rtol=1.e-12,atol=1.e-12)
    return result


def compare(scales):
    if (set(scales) != set(DIMENSIONS) or any(set(x) != set(RULE) for x in scales.values())):
        raise ValueError("All three decisions and all four populations are required")
    result = {k:{size:v[k] for size,v in scales.items()} for k in RULE}
    for i,j in CONTRASTS:
        result[i+j] = {size:v[j]-v[i] for size,v in scales.items()}
    for label,seq in result.items():
        yield dict(effect=label,small30=seq[(3000,30)],large30=seq[(10000,30)],
                   small100=seq[(3000,100)],large100=seq[(10000,100)],**design(seq))


def restarts(folder, cfg, proof, data):
    tests = []
    step = json.loads((folder/"checked_50.json").read_bytes())
    for k in RESTARTS:
        n = str(k+1)
        p = folder/f"replay_{n}.json"
        stamp = digest(p)
        d = json.loads(p.read_bytes())
        row = data[k]
        if (stamp != proof["replays"][n] or (k == 40 and step["replays"][n] != stamp)
                or row["decisions"] != d["decisions"] or d["cycle"]!=k+1
                or d["attempts"] != row["metrics"]["proposed_trade_count"]
                or d["trades"] != row["metrics"]["accepted_trade_count"] or d["columns"] != 14):
            raise ValueError(f"{folder}: replay mismatch at {n}")
        tests.append(d)
    f = folder/"ladder.json"
    detail = json.loads(f.read_bytes())
    all_days = detail["decisions"]["samples"]["all"]
    if (digest(f)!=proof["people"] or all_days["turns"]!=50*cfg.population
            or detail["households"]["people"]!=cfg.population):
        raise ValueError("Wrong middle-stage samples")
    return dict(rows=tests, household=detail, stamp=digest(folder/"checked_500.json"))


def trace(folder):
    data = []
    for stop in schedule(0, END):
        data.extend(json.loads((folder/f"rows_{stop}.json").read_bytes()))
    if len(data)!=END or any(row["cycle"]!=i+1 for i,row in enumerate(data)):
        raise ValueError("Unordered trial")
    return data


def extra(folder, n,m,k,seed,controls):
    paired = json.loads((folder/"paired.json").read_bytes())
    cfg = config(n,m,k,seed)
    meta = signature(cfg,RULE[k],END)
    proof = json.loads((folder/"checked_500.json").read_bytes())
    state = verified_states(folder,meta,deep=True)
    if (meta != json.loads((folder/"trial.json").read_bytes()) or state["cycles"] != END
            or proof["cycles"] != END or proof["archives"] != state["archives"]
            or proof["blocks"] != state["blocks"] or proof["trial"] != digest(folder/"trial.json")
            or proof["controls"] != digest(folder/"paired.json") or paired["old"] != controls
            or paired["initial"] != dict(shape=[n,m,100],seed=seed,fields=state["fields"])
            or paired["methods"] != {f:digest(Path(__file__).with_name(f)) for f in METHODS}):
        raise ValueError(f"{folder}: missing verified trajectory")
    data = trace(folder)
    details = restarts(folder,cfg,proof,data)
    people,metrics,pay,products,_,start,end = join(folder)
    if (start != 0 or end != END or products["pay"].shape!=(END,m) or np.any(pay["loss"])
            or np.any(np.abs(products["pay_value"].sum(axis=1)-pay["consumption_value"])
                      > 1.e-10 * np.maximum(1.,pay["consumption_value"]))):
        raise ValueError("Missing or altered payment measurements")
    last=(m+3)//4
    np.testing.assert_array_equal(products["pay"][:,:last].sum(axis=1),pay["rare_consume"])
    np.testing.assert_allclose(products["pay_value"][:,:last].sum(axis=1),pay["rare_value"],
                               rtol=1.e-10,atol=1.e-10)
    windows = {f"{i}-{j}":interval(people,metrics,pay,n,i,j) for i,j in PERIODS}
    slips = [dict(cycle=row["cycle"],**audit_loss(x)) for row in data for x in row["exceptions"]]
    if len(slips) != int(pay["negative"].sum()):
        raise ValueError("Missing exchange exceptions")
    phases = {}
    for width in (5,10,20):
        for off in (0,width//2):
            events = trial(people,metrics,width=width,offset=off)
            phases[f"{width}_{off}"] = dict(counts=events["counts"],worst=(events["worst"] or {}).get("drop"))
    report = phase_keys(dict(summary=windows,phases=phases,negative=len(slips),
                            max_loss=float(pay["loss_max"].max()),settled=int(pay["trades"].sum()),
                            meta=digest(folder/"complete.json"),settings=digest(folder/"trial.json"),
                            exceptions=slips))
    return report,data,details


def prior(folder, n, m, k, seed, original, old):
    if n==3000:
        q = phase_keys(measure(folder.parent,n,seed,RULE[k]))
        if m!=30 or (k!="P" and q!=old["pairs"][RULE[k]][str(seed)]["small"]):
            raise ValueError("Different pre-existing small-scale trial")
        prices = load_series(folder/"prices.jsonl",END)
        keys = [f"{t}_{j}" for t in ("attempts","settlements","published") for j in range(4)]
        metrics = [json.loads(row) for row in (folder/"metrics.jsonl").read_bytes().splitlines()]
        data = [dict(cycle=i+1,metrics=row,decisions={key:int(prices[key][i]) for key in keys})
                for i,row in enumerate(metrics)]
    else:
        q = (old["pairs"][RULE[k]][str(seed)]["large"] if m==30 else
             original["results"][str(seed)]["cases"][k]["stats"])
        report = phase_keys(measure(folder.parent,n,seed,RULE[k]))
        if any(q[x]!=v for x,v in report.items()):
            raise ValueError("Existing large-scale results changed")
        data = trace(folder)
    return q,data,None


def make_rows(seed, cases):
    items = {}
    separations = {}
    for size, data in cases.items():
        name = f"{size[0]}_{size[1]}"
        if set(data)!=set(RULE):
            raise ValueError(f"{name}: not all decisions reported")
        separations[name] = {i+j:separation(data[i][1],data[j][1]) for i,j in CONTRASTS}
        for key,(q,_,extra_) in data.items():
            items[name+"_"+key] = dict(cycles=END,settled=q["settled"],negative=q["negative"],
                                        max_loss=q["max_loss"],summary=q["summary"],phases=q["phases"],
                                        reference=q["meta"], settings=q["settings"], verification=extra_,
                                        errors=q.get("exceptions"))
    grid = []
    for period in ("101-500","401-500"):
        for metric in MEASURES:
            x = {sz:{k:r[0]["summary"][period][metric] for k,r in rows.items()}
                 for sz,rows in cases.items()}
            for row in compare(x):
                grid.append(dict(seed=seed, period=period, metric=metric, **row))
    return dict(cases=items, first=separations, comparisons=grid)


def build(runs, out, results, originals_only):
    native = digest(native_binary_path())
    controls = verify_existing(runs,out,native)
    files = [results/"price_pause_comparison.json",results/"price_matched_scale.json"]
    study, old = [json.loads(p.read_bytes()) for p in files]
    if (study["native"]!=native or old["binary"]!=native
            or old["script"]!=digest(Path(__file__).with_name("price_matched_scale.py"))):
        raise ValueError("Mixed native or analysis method")
    tables = {}
    for seed in SEEDS:
        cases = {}
        for n,m in DIMENSIONS:
            data = {}
            for k in RULE:
                folder = source(runs,out,n,m,k,seed)
                if (n,m,k) in NEW:
                    if originals_only:
                        continue
                    data[k] = extra(folder,n,m,k,seed,controls)
                else:
                    data[k] = prior(folder,n,m,k,seed,study,old)
            cases[n,m]=data
            print(seed,n,m,*data,flush=True)
        tables[seed] = ({"checked":sum(len(r) for r in cases.values())} if originals_only
                        else make_rows(seed,cases))
    return dict(binary=native,controls=controls,comparison_files={p.as_posix():digest(p) for p in files},
                methods={f:digest(Path(__file__).with_name(f)) for f in SCRIPTS},
                original_only=originals_only, results=tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/price_grid"))
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--originals-only",action="store_true")
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        panel = build(args.runs,args.root,args.results,args.originals_only)
        if not args.originals_only:
            rows = [r for s in SEEDS for r in panel["results"][s]["comparisons"]]
            path = args.out.with_suffix(".csv")
            with path.open("w",encoding="utf-8",newline="") as stream:
                writer = csv.DictWriter(stream,fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            panel["table"]=digest(path)
        _atomic_write_json(args.out.with_suffix(".json"),panel)
