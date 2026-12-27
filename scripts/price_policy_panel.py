"""Cross-seed price decisions and welfare. Archive controls have no new private traces."""
import json
from dataclasses import asdict
from pathlib import Path
from collections import Counter

import numpy as np

from scripts.acceptance_history import digest
from scripts.analyze_price_trials import load_series, EXTRA, PERIODS, summarize, drawdown, read
from scripts.run_price_trials import configuration, ROOT, SEEDS
from scripts.run_stock_comparison import stock_config
from scripts.run_inventory_pairs import STANDARDIZATION_SEEDS

TRIALS = Path("experiment_results")
ADDITIONAL = Path("runs/price_confirmation_f32")
OLD = Path("runs/standardization_3000_30_100_500_2063_2081")
POLICIES = ("personal", "window", "step", "ledger", "delivery", "single", "simple")
PERIOD = "101-500"


def matched_archive(seed):
    folder = OLD/f"{seed}_control"
    manifest = read(OLD/"experiment.json")
    metadata = read(folder/"checkpoint_latest.json")
    if (metadata["cycle"]!=500 or metadata["native_basket_execution"]["selected"]!="optimized"
            or metadata["config"]!=manifest["configs"][folder.name]
            or stock_config(metadata["config"])!=asdict(configuration(seed,"control"))):
        raise ValueError(f"Different control policy: {folder}")
    rows = load_series(folder/"metrics.jsonl",500)
    periods = {}
    for a,b in PERIODS:
        values = periods[f"{a}-{b}"] = summarize(rows,a,b)
        values.update({k:float(rows[k][a-1:b].mean()) for k in EXTRA})
    return dict(binary=manifest["native_sha256"], source=str(folder), periods=periods,
                metrics_sha256=digest(folder/"metrics.jsonl"),
                swings={k:{str(w):drawdown(rows[k],101,w) for w in (5,10,20)}
                        for k in ("living_standard_mean","living_standard_median","production_total","accepted_trade_volume")})


def read_reports():
    data = read(TRIALS/"price_trials.json")["results"]
    for file in ("price_step", "price_confirmation", "price_ledger", "price_confirm_ledger",
                 "price_alternatives", "price_confirm_alternatives",
                 "price_simple", "price_confirm_simple"):
        for name, result in read(TRIALS/(file+".json"))["results"].items():
            if name in data and data[name]!=result:
                raise ValueError(f"Changed trial {name}")
            data[name]=result
    for s in STANDARDIZATION_SEEDS:
        data[f"{s}_control"]=matched_archive(s)
    for name,value in data.items():
        if "source" in value:
            continue
        folder=(ROOT if int(name.split("_")[0]) in SEEDS else ADDITIONAL)/name
        for k in ("metrics","prices"):
            if digest(folder/(k+".jsonl"))!=value[k+"_sha256"]:
                raise ValueError(f"Changed journal {folder}")
    return data


def aggregate(data,seeds):
    report = {}
    for arm in ("control", *POLICIES):
        runs = [data[f"{s}_{arm}"] for s in seeds]
        periods = {}
        for period in (PERIOD,"401-500"):
            rows = [r["periods"][period] for r in runs]
            keys = sorted(set.intersection(*(set(row) for row in rows)))
            periods[period] = {k:float(np.mean([row[k] for row in rows])) for k in keys
                               if all(row[k] is not None for row in rows)}
        changes = {}
        for metric in ("living_standard_mean","living_standard_median","production_total","accepted_trade_volume"):
            values = [r["swings"][metric]["10"] for r in runs]
            changes[metric] = dict(falls=[v["fall"] for v in values],
                                   recovered=[v["recovered_end"] is not None for v in values])
        record = report[arm] = dict(periods=periods,changes=changes)
        if arm!="control":
            for group in ("all","rare","other"):
                summaries = [r["replay"]["summary"][group] for r in runs]
                totals = {k:sum((Counter(v[k]) for v in summaries), Counter()) for k in ("pricing","payments")}
                count = totals["payments"]
                record[group] = dict(**totals, sole_payment_share=count["unique"]/count["n"])
    for a,b in (("control","personal"),("personal","window"),("personal","step"),
                ("window","step"),("window","ledger"),("ledger","delivery"),
                ("window","delivery"),("window","single"),
                ("delivery","simple"),("single","simple"),("window","simple")):
        name = b+"_minus_"+a
        pairs = [(data[f"{s}_{a}"]["periods"][PERIOD],data[f"{s}_{b}"]["periods"][PERIOD]) for s in seeds]
        keys = sorted(set.intersection(*(set(x)&set(y) for x,y in pairs)))
        report[name] = {k:[v[k]-u[k] for u,v in pairs] for k in keys
                        if all(v[k] is not None and u[k] is not None for u,v in pairs)}
    # Same seeds, four corners: change in the effect of single-counting
    # when sale quantities switch from mixed to role-specific.
    left = report["simple_minus_delivery"]
    right = report["single_minus_window"]
    report["delivery_single_interaction"] = {
        k: [a-b for a,b in zip(left[k],right[k])] for k in sorted(left.keys() & right.keys())
    }
    return report


if __name__ == "__main__":
    data = read_reports()
    report = dict(sources={k:v["metrics_sha256"] for k,v in data.items()},
                  archived_controls={k:v for k,v in data.items() if "source" in v})
    for key, seeds in (("exploration",SEEDS),("confirmation",STANDARDIZATION_SEEDS),
                       ("all",SEEDS+STANDARDIZATION_SEEDS)):
        report[key] = dict(seeds=seeds,summary=aggregate(data,seeds))
    (TRIALS/"price_policy_panel.json").write_text(json.dumps(report,indent=1,allow_nan=False)+"\n",encoding="utf-8")
