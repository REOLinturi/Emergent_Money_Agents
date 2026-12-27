"""Cross-check realized outcomes and paired surplus-rule experiments; one seed, one unit."""
import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.analyze_price_trials import load_series, evaluate
from scripts.compare_price_decisions import changes, compare_snapshots, read, SAMPLES
from scripts.price_household_panel import read_panel, outcomes
from scripts.run_price_trials import configuration
from scripts.run_stock_comparison import stock_config


def journal(folder):
    return tuple(load_series(folder/k,500) for k in ("metrics.jsonl","prices.jsonl"))


def recheck(root, previous, seed):
    name = f"{seed}_retail"
    a, b = previous/name, root/name
    ma,pa = journal(a)
    mb,pb = journal(b)
    delta = changes(ma,mb,pa,pb)
    if (delta["metrics"]["count"] or delta["other_diagnostics"] or
            any(delta[k]["count"] for k in ("published","attempts","settlements"))):
        raise ValueError(f"Unmatched control trace: {seed}")
    configs = [read(f/"trial.json")["config"] for f in (a,b)]
    for c in configs:
        if stock_config(c)!=asdict(configuration(seed,"retail")):
            raise ValueError("Unmatched price rule")
    for d in (a,b):
        verified = read(d/"verified.json")
        for key in ("prices","metrics"):
            if verified[key+"_sha256"] != digest(d/f"{key}.jsonl"):
                raise ValueError("Changed file")
    samples = {t:compare_snapshots(a,b,t,configs) for t in SAMPLES}
    if any(v["different"] or not v["history_matches"] or not v["scalars_match"] for v in samples.values()):
        raise ValueError("Mismatched control state")
    return dict(deltas=delta, checkpoints=samples)


def summarize(root, arm, seed):
    folder = root/f"{seed}_{arm}"
    r = evaluate(root,seed,arm)
    manifest = read(folder/"verified.json")
    if manifest.get("decisions")!="blake2b-128" or manifest.get("live_requested")!="1":
        raise ValueError("Missing complete decision records")
    cfg = configuration(seed,arm)
    data = read_panel(folder,manifest["outcomes"],500,cfg.population)
    if not (load_series(folder/"prices.jsonl",500)["live"]==1).all():
        raise ValueError("Wrong search")
    mean,fx = data["mean"],data["fixed"]
    if (mean<0).any() or (fx>mean+1.e-6).any() or ((data["shortfall"]>0.01)&~data["failed"]).any():
        raise ValueError("Inconsistent household measures")
    r["outcomes"] = {f"{a}-{b}":outcomes(data,a,b) for a,b in
                    ((1,500),(101,500),(401,500),(41,50),(151,160),(301,310),(491,500))}
    r["blocks"] = manifest["outcomes"]
    return r


def indicators(r, period):
    hh = r["outcomes"][period]
    econ = r["periods"][period]
    gaps = hh["shortfall"]
    return dict(mean=hh["living"]["mean"],median=hh["living"]["median"],p10=hh["living"]["p10"],
                gini=hh["living_gini"],fixed=hh["fixed"]["median"],fixed_p10=hh["fixed"]["p10"],
                ls_floor=hh["below_baseline"]["share"], misses=gaps["share"],
                gap_3=gaps["streak_3"]/hh["population"], duration=gaps["count"]/max(1,gaps["episodes"]),
                gap_depth=hh["gap_depth_sum"]/max(1,gaps["count"]), target=hh["target"]["mean"],
                cuts=hh["deep_cuts"]/((hh["periods"]-1)*hh["population"]),
                drops=hh["actual_drops"]/((hh["periods"]-1)*hh["population"]),
                gap_order=hh["position"][-1]["shortfall"]-hh["position"][0]["shortfall"],
                mean_order=hh["position"][-1]["living"]-hh["position"][0]["living"],
                **{k:econ[k] for k in ("pooled_tce","pooled_spoilage","aspiration_shortfall_share",
                      "production_total","rare_pay","rare_paid","rare_goods_exchange_media_share",
                      "value_weighted_rare_goods_monetary_share","accepted_trade_volume")})


def aggregate(results, arms, seeds, period):
    grouped = {arm:[indicators(results[f"{s}_{arm}"],period) for s in seeds] for arm in arms}
    avg = {arm:{k:float(np.mean([r[k] for r in rows])) for k in rows[0]} for arm,rows in grouped.items()}
    paired = {}
    for arm in arms:
        if arm=="retail":
            continue
        paired[arm+"_minus_retail"]={k:[a[k]-b[k] for a,b in zip(grouped[arm],grouped["retail"])]
                                     for k in avg[arm]}
    if set(("bounded","clamp","passive"))<=set(arms):
        paired["interaction"]={k:[a-b-c for a,b,c in zip(paired["bounded_minus_retail"][k],
              paired["clamp_minus_retail"][k],paired["passive_minus_retail"][k])] for k in avg["retail"]}
    return dict(averages=avg, paired=paired)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--previous",type=Path)
    p.add_argument("--arms",nargs="+",default=["retail","clamp","passive","bounded","uses"])
    p.add_argument("--seeds",type=int,nargs="+",default=[2111,2113])
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if "retail" not in args.arms:
        p.error("Need the retail control")
    checks = {s:recheck(args.root,args.previous,s) for s in args.seeds} if args.previous else {}
    rows = {f"{s}_{a}":summarize(args.root,a,s) for s in args.seeds for a in args.arms}
    first = {}
    for s in args.seeds:
        ref,prices = journal(args.root/f"{s}_retail")
        for a in args.arms:
            if a=="retail":
                continue
            series,obs = journal(args.root/f"{s}_{a}")
            first[f"{s}_{a}"] = changes(ref,series,prices,obs)
    if len({r["binary"] for r in rows.values()})!=1:
        raise ValueError("Do not mix binaries")
    agg = {period:aggregate(rows,args.arms,args.seeds,period) for period in ("101-500","401-500")}
    for a,v in agg["101-500"]["averages"].items():
        print(a,*(round(v[k],4) for k in ("mean","median","p10","fixed","misses","gap_depth","drops","gini")))
    _atomic_write_json(args.out,dict(seeds=args.seeds,arms=args.arms,checks=checks,
        script=digest(Path(__file__)),results=rows,changes=first,periods=agg,
        note="One independent trajectory per seed. Household outcomes use pre-update demand and activation threshold. "
             "Rate summaries are per period; consecutive episodes are truncated at window edges."))
