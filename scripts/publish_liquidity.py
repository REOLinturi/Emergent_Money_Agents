"""Publish replay summaries beside, never inside, the original checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.liquidity import validate_windows
from scripts.analyze_standardization import analyze, read


def summarize_orders(samples):
    result = {}
    for group in ("all", "covered", "before", "previous", "extra", "gate", "strict", "unaffected"):
        vals = {k:np.sum([r[group][k] for r in samples], axis=0) for k in samples[0][group]}
        result[group] = {key: {k:v[ids].sum().item() for k,v in vals.items()}
                         for key,ids in (("rare",slice(8)), ("other",slice(8,None)),
                                         ("g0_g2",slice(3)), ("g0",slice(1)))}
    return result


def pack(payments, orders, buyers=None):
    windows = []
    for key in sorted(payments, key=int):
        daily = payments[key]["cycles"]
        dates = sorted(map(int, daily))
        w = dict(start=dates[0], end=dates[-1])
        for field in ("n", "unique", "recent_unique", "work"):
            w[field] = np.sum([row[field] for row in daily.values()], axis=0).tolist()
        if key in orders:
            r = orders[key]
            w["purchase"] = dict(cycle=int(key)+6, eligible=r["before"]["n"], extra=r["extra"]["n"],
                                 outlay=r["before"]["value"], increment=r["extra"]["extra_value"],
                                 strict=r["strict"]["n"], spent=r["extra"]["spend"],
                                 essential=r["extra"]["essential"])
            if buyers and key in buyers:
                people = {}
                for label, ids in (("rare",slice(8)), ("other",slice(8,None)), ("0",slice(1))):
                    observed = buyers[key]["g0" if label == "0" else label]
                    counts = {}
                    for field in ("before", "extra", "strict"):
                        if observed[field]["orders"] != sum(r[field]["n"][ids]):
                            raise ValueError("Buyer and order totals disagree")
                        counts[field] = observed[field]["agents"]
                    people[label] = counts
                w["purchase"]["people"] = people
        windows.append(w)
    return windows


def publish(root, payments, orders, output, buyers=None):
    report, series = analyze(root, payments)
    data = read(payments)
    buys = read(orders) if orders else None
    people = read(buyers) if buyers else None
    if buyers and (not buys or people["order_sha256"] != hashlib.sha256(orders.read_bytes()).hexdigest()):
        raise ValueError("Different purchase study")
    if buys and (buys["native_sha256"] != data["native_sha256"] or set(buys["arms"]) != set(data["arms"]) or
                 any(set(buys["arms"][n]) != set(p) for n,p in data["arms"].items())):
        raise ValueError("Incomplete or unrelated purchase audit")
    if buys:
        for name, samples in buys["arms"].items():
            for k, sample in samples.items():
                t = int(k)+6
                payments_at_t = data["arms"][name][k]["cycles"][str(t)]["n"]
                total = sum(payments_at_t) + sum(sample["all"]["n"])
                if total != series[name]["accepted_trade_count"][t-1]:
                    raise ValueError(f"{name}, cycle {t}: purchase and payment samples disagree")
    for name,p in data["arms"].items():
        folder = root/name
        cfg = report["experiment"]["configs"][name]
        log = (folder/"metrics.jsonl").read_bytes()
        digest = hashlib.sha256(log).hexdigest()
        if digest != report["arms"][name]["sha256"]:
            raise ValueError("Log changed while preparing the report")
        windows = pack(p, buys["arms"][name] if buys else {}, people["arms"][name] if people else None)
        cycle = int(series[name]["cycle"][-1])
        validate_windows(windows, cfg["goods"], cycle, cfg["population"])
        sidecar = dict(version=1, config=cfg, sha256=digest, bytes=len(log), cycle=cycle, windows=windows)
        dest = folder/"payment_audit.json"
        if dest.exists() and not buys and any("purchase" in w for w in read(dest)["windows"]):
            raise ValueError("Refusing to overwrite an existing purchase study")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(sidecar, allow_nan=False))
        tmp.replace(dest)
    if buys:
        arms = buys["arms"]
        summary = {}
        for label in ("control", "strength", "all", *arms):
            selected = [x for n,x in arms.items() if label=="all" or n==label or n.endswith("_"+label)]
            result = {str(int(k)+6):summarize_orders([x[k] for x in selected]) for k in sorted(selected[0],key=int)}
            result["pooled"] = summarize_orders([r for x in selected for r in x.values()])
            summary[label] = result
        output.write_text(json.dumps(summary, indent=1, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--payments", type=Path, default=Path("experiment_results/standardization_payments.json"))
    p.add_argument("--orders", type=Path)
    p.add_argument("--buyers", type=Path)
    p.add_argument("--output", type=Path, default=Path("experiment_results/anticipatory_summary.json"))
    args = p.parse_args()
    publish(**vars(args))
