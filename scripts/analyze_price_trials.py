"""Paired price-policy contrasts; trajectories, not individual trades, are replications."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from scripts.acceptance_history import digest
from scripts.analyze_stock_comparison import read, summarize, drawdown
from scripts.run_price_trials import configuration, ROOT, ARMS, SEEDS
from scripts.run_stock_comparison import stock_config
from scripts.replay_personal_prices import STARTS, SLICES

PERIODS = ((1, 500), (101, 500), (401, 500), (41, 60), (101, 200),
           (201, 300), (301, 400), (380, 450))
CONTRASTS = (("control", "personal"), ("personal", "window"),
             ("personal", "floor"), ("floor", "both"), ("window", "both"),
             ("personal", "step"), ("window", "step"), ("window", "ledger"),
             ("window", "continuous"), ("both", "continuous"), ("window", "single"),
             ("ledger", "delivery"), ("window", "delivery"),
             ("delivery", "simple"), ("single", "simple"), ("window", "simple"),
             ("delivery", "retail"), ("window", "retail"), ("control", "retail"))
ARCHIVE = Path("runs/inventory_pairs_3000_30_100_2039_2053")
EXTRA = ("fulfilled_share", "fixed_basket_living_standard_median", "fixed_basket_living_standard_p10",
         "living_standard_top_decile_share", "average_efficiency", "production_time_value",
         "stock_value_median", "price_average")


def ratio(a, b):
    return float(a / b) if b else None


def load_series(path, cycles):
    rows = [json.loads(l) for l in path.read_bytes().splitlines()]
    if [r["cycle"] for r in rows] != list(range(1, cycles+1)):
        raise ValueError(f"Incorrect cycle sequence: {path}")
    if any(r.keys() != rows[0].keys() for r in rows):
        raise ValueError(f"Inconsistent series: {path}")
    data = {k:np.asarray([row[k] for row in rows], dtype=float) for k in rows[0]}
    for k, v in data.items():
        valid = v if k != "p99" else v[data["merchants"] > 0]
        if not np.isfinite(valid).all():
            raise ValueError(f"Nonfinite {k}: {path}")
    return data


def aggregate(s, p, start, end):
    section = slice(start-1, end)
    out = summarize(s, start, end)
    out.update({k: float(s[k][section].mean()) for k in EXTRA})
    flow = {k: v[section].sum() for k,v in p.items()}
    for key in ("merchants", "rare_merchants", "consume", "used", "used_rare", "diverse", "diverse_rare"):
        out[key] = float(flow[key]/(end-start+1))
    out.update(rare_pay=ratio(flow["rare_consume"], flow["consume"]),
               rare_paid=ratio(flow["rare_value"], flow["consumption_value"]),
               rare_diverse_share=ratio(flow["diverse_rare"], flow["diverse"]),
               diverse_if_rare=ratio(flow["diverse_rare"], flow["used_rare"]),
               diverse_if_other=ratio(flow["diverse"]-flow["diverse_rare"], flow["used"]-flow["used_rare"]),
               jump_rate=ratio(flow["jumps"], flow["merchants"]),
               rare_jump_rate=ratio(flow["rare_jumps"], flow["rare_merchants"]))
    return out


def evaluate(root, seed, arm, check_archive=True):
    cfg = configuration(seed, arm)
    folder = root/f"{seed}_{arm}"
    manifest = read(folder/"trial.json")
    verified = read(folder/"verified.json")
    chk = read(folder/"checkpoint_latest.json")
    execution = chk["native_basket_execution"]
    if (stock_config(manifest["config"]) != asdict(cfg)
            or stock_config(verified["config"]) != asdict(cfg)
            or stock_config(chk["config"]) != asdict(cfg)
            or manifest["binary"] != verified["binary"] or verified["cycles"] != 500
            or chk["cycle"] != 500 or execution["selected"] != "optimized"
            or execution["rayon_workers"] != 8):
        raise ValueError(f"Unexpected run: {folder}")
    for name in ("metrics", "prices"):
        if verified[name+"_sha256"] != digest(folder/(name+".jsonl")):
            raise ValueError(f"Altered {name}: {folder}")
    s, p = (load_series(folder/f"{k}.jsonl", 500) for k in ("metrics","prices"))
    if not np.array_equal(s["accepted_trade_count"],p["trades"]):
        raise ValueError(f"Incomplete trade journal: {folder}")
    checked = 0
    if check_archive and arm == "control" and seed in SEEDS:
        old = load_series(ARCHIVE/f"{seed}_inventory_bid"/"metrics.jsonl",500)
        if old.keys() != s.keys():
            raise ValueError("Archived metric names differ")
        for key in old:
            np.testing.assert_array_equal(old[key], s[key], err_msg=key)
        checked = len(old)*500
    swings = {}
    for k in ("living_standard_mean", "living_standard_median", "production_total", "accepted_trade_volume"):
        swings[k] = {str(w): drawdown(s[k], 101, w) for w in (5,10,20)}
        ma = np.convolve(s[k][100:],np.ones(10)/10,mode="valid")
        swings[k]["volatility"] = float(np.log(ma[20:]/ma[:-20]).std())
    return dict(binary=verified["binary"], metrics_sha256=verified["metrics_sha256"],
                prices_sha256=verified["prices_sha256"], archive_equal_fields=checked,
                trades=int(p["trades"].sum()), negative=int(p["negative"].sum()),
                lost=int(p["loss"].sum()), max_loss=float(p["loss_max"].max()),
                max_ask=float(p["max_ask"].max()), min_ask=float(p["min_ask"].min()),
                max_merchant_p99=float(np.nanmax(p["p99"])), swings=swings,
                periods={f"{i}-{j}": aggregate(s,p,i,j) for i,j in PERIODS})


def compare(results, seeds, arms):
    out = {}
    for left,right in CONTRASTS:
        if left not in arms or right not in arms:
            continue
        effects = {}
        for seed in seeds:
            lo,hi = [results[f"{seed}_{arm}"]["periods"] for arm in (left,right)]
            effects[str(seed)] = {part: {k: hi[part][k]-v if v is not None and hi[part][k] is not None else None
                                         for k,v in lo[part].items()} for part in ("101-500", "401-500")}
        out[f"{right}_minus_{left}"] = effects
    return out


def combine_replays(folder, expected):
    samples = {}
    versions = {digest(Path(__file__).with_name("replay_personal_prices.py"))}
    policy = read(folder/"trial.json")["config"]
    if not policy.get("experimental_producer_deliveries"):
        versions.add("00962964fc843a7a4af85e160666848389227c218274ae2e65e725a41400f9fe")
    if not policy.get("experimental_retail_floor_in_scarcity") and not policy.get("experimental_producer_deliveries"):
        versions.add("ea86f5825ad9d2ab0874bd403e75a80a2e6a5cd451b9401f69f49e8d2a045acf")
    if not policy.get("experimental_price_gross_outflow") and not policy.get("experimental_retail_floor_in_scarcity"):
        # Original, net-delivery-only audit; it must never attest gross-flow runs.
        versions.add("bc73b4d69f2aa63ca4ee57e48692a615b9d864542168e3549f9d1d03dd039a26")
    for start in STARTS:
        audit = read(folder/f"replay_{start}.json")
        identity = audit["identity"]
        if (identity["start"]!=start or identity["source"]!=expected["metrics_sha256"]
                or identity["script"] not in versions):
            raise ValueError(f"Stale replay {folder} {start}")
        samples[start] = audit
    prices = load_series(folder/"prices.jsonl",500)
    if any(v["trades"]!=prices["trades"][i:i+10].sum() for i,v in samples.items()):
        raise ValueError("Incomplete replay")
    for i, sample in samples.items():
        days = slice(i+5,i+10)
        if (sample["payments"]["all"]["n"]!=prices["consume"][days].sum()
                or sample["payments"]["rare"]["n"]!=prices["rare_consume"][days].sum()):
            raise ValueError("Unmatched payment replay")
    summary = {}
    for group in SLICES:
        p,q = (sum((Counter(v[k][group]) for v in samples.values()),Counter())
               for k in ("pricing","payments"))
        rates = {k:ratio(p[k],p["retail"]) for k in (
            "up","floor_only","cheaper","floor_binding","learned","steep","capped",
            "scarcity","inconsistent","mismatch","shifted","markdown")}
        for key in ("scarcity","learned","floor_only","surplus","shifted"):
            for event in ("sold","stocked","both","idle","markdown"):
                rates[key+"_"+event] = ratio(p[key+"_"+event],p[key])
        summary[group] = dict(pricing=p, payments=q, rates=rates,
            unique=ratio(q["unique"],q["n"]), recent_unique=ratio(q["recent_unique"],q["n"]),
            broad_unique=ratio(q["broad_unique"],q["broad"]), lost_fraction=ratio(q["loss"],q["n"]))
    quintiles = {str(b):sum((Counter(v["quintiles"][str(b)]) for v in samples.values()),Counter())
                 for b in range(1,6)}
    return dict(summary=summary, samples=samples, quintiles=quintiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=tuple(ARMS))
    parser.add_argument("--out", type=Path, default=Path("experiment_results/price_trials.json"))
    parser.add_argument("--replays", action="store_true")
    args = parser.parse_args()
    results = {}
    for seed in args.seeds:
        for arm in args.arms:
            r = results[f"{seed}_{arm}"] = evaluate(args.root,seed,arm)
            if args.replays:
                r["replay"] = combine_replays(args.root/f"{seed}_{arm}",r)
            p = r["periods"]["101-500"]
            print(seed,arm,r["negative"],*(round(p[k],5) for k in (
                "living_standard_mean","living_standard_median","living_standard_p10",
                "aspiration_shortfall_share","living_standard_gini","pooled_tce",
                "rare_pay","rare_paid","jump_rate")))
    report = dict(base=asdict(configuration(args.seeds[0],"control")), seeds=list(args.seeds),
                  changes={a:ARMS[a] for a in args.arms}, results=results,
                  effects=compare(results,args.seeds,args.arms))
    args.out.write_text(json.dumps(report,indent=1,allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
