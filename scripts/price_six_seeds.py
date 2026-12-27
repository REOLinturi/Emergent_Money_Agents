"""Join the four development and two validation seeds, not the unpaired rules."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scripts.acceptance_history import digest
from scripts.analyze_price_trials import evaluate
from scripts.price_policy_panel import read_reports, TRIALS, read
from scripts.compare_price_decisions import ARMS

OLD, NEW = (2039,2053,2063,2081), (2111,2113)
IDENTICAL = ("control","personal","window","delivery")


def estimates(data, seeds, arms):
    panel = {}
    for period in ("101-500","401-500"):
        values, diffs = {}, {}
        series = {a:[data[f"{s}_{a}"]["periods"][period] for s in seeds] for a in arms}
        for a,items in series.items():
            shared = sorted(set.intersection(*(set(x) for x in items)))
            values[a] = {k:float(np.mean([x[k] for x in items])) for k in shared
                         if all(x[k] is not None for x in items)}
        for left,right in [*zip(arms,arms[1:]), ("control","delivery"),("window","retail"),("control","retail")]:
            if right not in series:
                continue
            keys = sorted(values[right].keys() & values[left].keys())
            diffs[right+"_minus_"+left] = {k:[v[k]-u[k] for u,v in zip(series[left],series[right])]
                                            for k in keys}
        panel[period] = dict(averages=values,paired=diffs)
    for a in arms:
        runs = [data[f"{s}_{a}"] for s in seeds]
        measures = panel[a] = {}
        for k in ("living_standard_mean","living_standard_median","production_total","accepted_trade_volume"):
            measures[k] = [r["swings"][k]["10"] for r in runs]
        traced = [r for r in runs if "replay" in r]
        measures["traced"] = [s for s,r in zip(seeds,runs) if "replay" in r]
        measures["accepted"] = sum(r["trades"] for r in traced)
        measures["negative"] = sum(r["negative"] for r in traced)
        for group in ("all","rare","other"):
            items = [r["replay"]["summary"][group] for r in traced]
            counts = {k:sum((Counter(v[k]) for v in items),Counter()) for k in ("pricing","payments")}
            prices, pay = counts["pricing"], counts["payments"]
            measures[group] = dict(**counts, sole=pay["unique"]/pay["n"],
                                    large_per_learned=prices["steep"]/prices["learned"],
                                    reprice_inconsistent=prices["inconsistent"]/prices["learned"])
    return dict(seeds=seeds,**panel)


if __name__=="__main__":
    root = Path("runs/price_holdout")
    d = read_reports()
    report = read(TRIALS/"price_holdout.json")
    for s in NEW:
        for a in ARMS:
            key = f"{s}_{a}"
            x = report["results"][key]
            if x["metrics_sha256"]!=evaluate(root,s,a)["metrics_sha256"]:
                raise ValueError(f"Different journal for {key}")
            d[key] = x
    joined = dict(original=estimates(d,OLD,IDENTICAL),holdout=estimates(d,NEW,ARMS),
                  all=estimates(d,OLD+NEW,IDENTICAL),
                  sources={f"{s}_{a}":d[f"{s}_{a}"]["metrics_sha256"]
                           for s in OLD+NEW for a in (IDENTICAL if s in OLD else ARMS)},
                  note="Only matched policies aggregated across 6; 2 historical controls lack transfer traces. "
                       "Macro summaries weight each trajectory equally; micro event counts are pooled.",
                  script=digest(Path(__file__)))
    (TRIALS/"price_six_seeds.json").write_text(json.dumps(joined,indent=1,allow_nan=False)+"\n",encoding="utf-8")
