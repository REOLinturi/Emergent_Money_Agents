"""Join private-outcome trials without treating household-days as independent seeds."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_surplus_panel import indicators
from scripts.run_price_trials import configuration
from scripts.run_stock_comparison import stock_config


def contrast(left, right):
    if left.keys() != right.keys():
        raise ValueError("Mismatched settings")
    changed = {k:[v,right[k]] for k,v in left.items() if right[k]!=v}
    if len(changed)!=1 or not next(iter(changed)).startswith("experimental_"):
        raise ValueError(f"Expect a single policy contrast, got {changed}")
    return changed


def outcomes(r, material, motion, shelf):
    y = indicators(r,"101-500")
    y.update({"late_"+k:v for k,v in indicators(r,"401-500").items()
              if k in ("median","p10","mean","fixed","misses","gini","ls_floor")})
    p = r["periods"]["101-500"]
    y.update({k:p[k] for k in ("merchants","rare_merchants","average_efficiency","accepted_trade_count",
                              "inventory_trade_volume","stock_total","rare_diverse_share")})
    for key in ("living_standard_mean","production_total","accepted_trade_volume"):
        draw = r["swings"][key]["10"]
        y["drawdown_"+key] = draw["fall"]
        y["recovered_"+key] = int(draw["recovered_end"] is not None)
    w = motion["windows"]["10"]
    y.update({k:w[k] for k in ("median_smoothed","p10_smoothed","gini_smoothed","sustained_20")})
    for event in ("large_up","large_cut","small_up"):
        e = w["events"][event]
        for key in ("share","missed","next_cut","under_twenty"):
            y[event+"_"+key] = e[key]
    m = material["summary"]
    if m["people"]!=r["outcomes"]["101-500"]["population"]*40:
        raise ValueError("Incomplete material sample")
    y.update({key+"_share":m[key]/m["physical"] for key in ("direct","stock","production")})
    y.update({key+"_time":m[key]/m["time_budget"] for key in ("work","own_work","work_other")})
    y.update({key:m[key]/m["people"] for key in ("no_payment_after","available_after","full_from_store",
              "unmet_base","concealed_base","under_with_time","own_nine_tenths","deficit_people")})
    y["stocking_increase"] = shelf["totals"]["raise_bid_while_stocking"]/max(1,shelf["totals"]["stocking"])
    y["empty_increase"] = shelf["totals"]["stock_empty_through_raise_bid"]/max(1,shelf["totals"]["stock_empty_through"])
    return y


def differences(before, after):
    if not before or before.keys()!=after.keys():
        raise ValueError("Unpaired seeds")
    result = {}
    for key in next(iter(before.values())):
        xs = [before[s][key] for s in before]
        ys = [after[s][key] for s in before]
        # Never turn the absence of an event into a zero conditional risk.
        if None in xs or None in ys:
            result[key] = None
        else:
            delta = [y-x for x,y in zip(xs,ys)]
            result[key] = dict(before=mean(xs),after=mean(ys),mean_delta=mean(delta),
                               delta=dict(zip(before,delta)),higher=sum(d>0 for d in delta),
                               lower=sum(d<0 for d in delta))
    return result


def compare(root, prefix, pairs):
    paths = {k:prefix.with_name(prefix.name+"_"+k+".json") for k in
             ("panel","motion","shelves","material")}
    sources = {k:json.loads(v.read_bytes()) for k,v in paths.items()}
    panel = sources["panel"]
    seeds = panel["seeds"]
    arms = panel["arms"]
    expected = {f"{s}_{a}" for s in seeds for a in arms}
    if not expected or len(expected)!=len(seeds)*len(arms) or set(panel["results"])!=expected:
        raise ValueError("Need distinct, fully crossed conditions")
    for k in ("motion","shelves","material"):
        if set(sources[k]["trials"])!=expected:
            raise ValueError(f"Different conditions: {k}")
    configs,rows = {},{}
    for a in arms:
        by_seed = rows[a] = {}
        for seed in seeds:
            label = f"{seed}_{a}"
            folder = root/label
            v = folder/"verified.json"
            verified = json.loads(v.read_bytes())
            r = panel["results"][label]
            m,w,s = (sources[k]["trials"][label] for k in ("material","motion","shelves"))
            match = stock_config(verified["config"])
            if (match!=asdict(configuration(seed,a)) or verified["cycles"]!=500
                    or r["binary"]!=verified["binary"] or r["blocks"]!=verified["outcomes"]
                    or w["journal"]!=digest(v) or s["source"]!=r["metrics_sha256"]
                    or set(m["cycles"])!={str(i+n) for i in [40,150,300,490] for n in range(1,11)}):
                raise ValueError(f"Unmatched trial: {label}")
            for name in ("metrics","prices"):
                key = name+"_sha256"
                if not digest(folder/(name+".jsonl"))==verified[key]==r[key]:
                    raise ValueError(f"Unmatched journal: {label} {name}")
            configs[label] = match
            by_seed[seed] = outcomes(r,m,w,s)
    results = {}
    for before,after in pairs:
        changes = [contrast(configs[f"{seed}_{before}"],configs[f"{seed}_{after}"]) for seed in seeds]
        if any(c!=changes[0] for c in changes):
            raise ValueError("Contrasts differ by seed")
        results[after+"_minus_"+before] = dict(settings=changes[0],metrics=differences(rows[before],rows[after]))
    return dict(script=digest(Path(__file__)),sources={k:digest(path) for k,path in paths.items()},
                seeds=seeds,arms=arms,estimates=rows,contrasts=results,
                scope="One paired trajectory per seed. Periods 101..500 (late 401..500); 10-cycle motion and "
                      "drawdowns. Material observations only at 41..50,151..160,301..310,491..500. "
                      "Shelf events use the last nine of each such window. No inference across overlapping windows.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--prefix",type=Path,required=True)
    p.add_argument("--pair",action="append",nargs=2,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    result = compare(args.root,args.prefix,args.pair)
    _atomic_write_json(args.out,result)
    for k,rec in result["contrasts"].items():
        print(k,*(round(rec["metrics"][m]["mean_delta"],4) for m in
                  ("median","p10","gini","misses","sustained_20","work_other_time","rare_pay")))
