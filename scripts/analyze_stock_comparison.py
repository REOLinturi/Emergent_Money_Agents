"""Summarize paired stock runs, keeping per-period indexes and pooled flows separate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ARMS = ("control", "wide", "both")
FIELDS = (
    "living_standard_mean", "living_standard_median", "fixed_basket_living_standard_mean",
    "living_standard_p10", "living_standard_p90", "living_standard_gini",
    "stock_value_gini", "aspiration_shortfall_share", "accepted_trade_count",
    "accepted_trade_volume", "inventory_trade_volume", "production_total", "stock_total",
    "tce_share_of_output_value", "spoilage_share_of_output_value",
    "rare_goods_monetary_share", "value_weighted_rare_goods_monetary_share",
    "rare_goods_exchange_media_share", "monetary_concentration",
    "value_weighted_monetary_concentration", "exchange_media_concentration",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(series, start, end):
    data = {k: v[start-1:end] for k, v in series.items()}
    return {**{k: float(data[k].mean()) for k in FIELDS},
            "pooled_tce": float(data["tce_cost_in_time_total"].sum()/data["production_time_value"].sum()),
            "pooled_spoilage": float(data["spoilage_cost_in_time_total"].sum()/data["production_time_value"].sum()),
            "ls_std": float(data["living_standard_mean"].std()),
            "ls_min": float(data["living_standard_mean"].min()),
            "ls_max": float(data["living_standard_mean"].max())}


def drawdown(values, start=1, window=10):
    # Non-anticipating rolling average; labels are the LAST cycle of each window.
    smoothed = np.convolve(values[start-1:], np.ones(window)/window, mode="valid")
    prefix = np.maximum.accumulate(smoothed)
    low = int(np.argmax(1 - smoothed/prefix))
    high = int(np.argmax(smoothed[:low+1]))
    recovery = np.flatnonzero(smoothed[low:] >= smoothed[high])
    offset = start + window - 1
    return dict(high_end=high+offset, low_end=low+offset, high=float(smoothed[high]),
                low=float(smoothed[low]), fall=float(1-smoothed[low]/smoothed[high]),
                recovered_end=low+offset+int(recovery[0]) if recovery.size else None)


def goods_summary(samples, cycles):
    panel = [samples[str(i)] for i in cycles]
    if any([g["id"] for g in rows] != list(range(30)) or
           [g["id"] for g in rows if g["rare"]] != list(range(8)) for rows in panel):
        raise ValueError("Unexpected product panel")
    result = {}
    for key in ("quantity", "value", "media", "purity", "merchant_value"):
        raw = np.array([[g[key] for g in rows] for rows in panel])
        shares = raw/raw.sum(axis=1, keepdims=True)
        mean = shares.mean(axis=0)
        leaders = np.argmax(raw, axis=1)
        result[key] = dict(mean_shares=mean.tolist(), top5=np.argsort(-mean)[:5].tolist(),
                           mean_rare=float(mean[:8].sum()), mean_first3=float(mean[:3].sum()),
                           leading_goods=leaders.tolist(), rare_leads=int((leaders < 8).sum()),
                           max_single_share=float(shares.max()))
    result["mean_merchants"] = np.mean([[g["merchants"] for g in rows] for rows in panel], axis=0).tolist()
    result["mean_both_ways"] = np.mean([[g["both_ways"] for g in rows] for rows in panel], axis=0).tolist()
    return result


def analyze(root, goods, target):
    manifest = read(root / "comparison.json")
    configs = manifest["configs"]
    if goods["manifest"] != manifest or goods["root"] != str(root):
        raise ValueError("Unrelated product observations")
    flags = ("experimental_stock_f64", "experimental_no_roundtrip")
    fixed = dict(population=3000, seed=2009, goods=30, acquaintances=100, active_acquaintances=100,
                 demand_candidates=30, supply_candidates=30, tce_f64=True)
    samples = goods["samples"]
    common = sorted(set.intersection(*(set(map(int, samples[k])) for k in ARMS)))
    common = [i for i in common if i <= target]
    late = [i for i in common if i > target - 100]
    result = dict(root=str(root), native_sha256=manifest["native_sha256"], target=target,
                  common_samples=common, late_samples=late, arms={})
    for arm, expected in zip(ARMS, [(False, False), (True, False), (True, True)]):
        folder = root / arm
        checkpoint = read(folder / "checkpoint_latest.json")
        cfg = configs[arm]
        if (cfg != dict(configs["control"], **fixed, **dict(zip(flags, expected))) or
                checkpoint["config"] != cfg or checkpoint["cycle"] < target or
                checkpoint["native_basket_execution"]["selected"] != "optimized"):
            raise ValueError(f"{arm}: wrong inputs or incomplete run")
        lines = (folder / "metrics.jsonl").read_bytes().splitlines(keepends=True)
        rows = [json.loads(row) for row in lines[:target]]
        if [r["cycle"] for r in rows] != list(range(1, target+1)):
            raise ValueError(f"{arm}: incomplete or duplicate rows")
        series = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        if not all(np.isfinite(v).all() for v in series.values()):
            raise ValueError(f"{arm}: nonfinite metrics")
        panel = dict(sha256=hashlib.sha256(b"".join(lines[:target])).hexdigest(),
                     native=checkpoint["native_basket_execution"], means={})
        ranges = [(1, target), (1, 20), (21, 60), (41, 60), (61, 80), (81, 100),
                  (101, target), (target-99, target), (target, target)]
        ranges += [(i, i+99) for i in range(1, target-98, 100)]
        for start, end in ranges:
            panel["means"][f"{start}-{end}"] = summarize(series, start, end)
        panel["ls_rolling"] = {str(i): drawdown(series["living_standard_mean"], i)
                               for i in (1, 101, 201, 301) if i+9 <= target}
        panel["blocks"] = [summarize(series, i, min(i+19, target))
                           for i in range(1, target+1, 20)]
        panel["peaks"] = {}
        for key in FIELDS:
            peak = int(np.argmax(series[key]))
            panel["peaks"][key] = dict(cycle=peak+1, value=float(series[key][peak]))
        for name, periods in [("products", common), ("late_products", late)]:
            if periods:
                panel[name] = goods_summary(samples[arm], periods)
        result["arms"][arm] = panel
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("goods", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--target", type=int, default=500)
    args = parser.parse_args()
    if args.target < 110:
        parser.error("Expected at least 110 completed cycles")
    report = analyze(args.root, read(args.goods), args.target)
    args.dest.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for name, panel in report["arms"].items():
        print(name, panel["ls_rolling"]["1"], flush=True)
