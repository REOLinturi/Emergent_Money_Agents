"""Compare wide-stock policies at common cycles and archived product dates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .analyze_stock_comparison import read, drawdown, goods_summary, summarize
    from .run_stock_comparison import stock_config
else:
    from analyze_stock_comparison import read, drawdown, goods_summary, summarize
    from run_stock_comparison import stock_config


def summarize_arm(folder, products, dates):
    raw = (folder / "metrics.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if [r["cycle"] for r in rows] != list(range(1, 501)):
        raise ValueError(f"Incomplete series: {folder}")
    series = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    if not all(np.isfinite(v).all() for v in series.values()):
        raise ValueError(f"Nonfinite metric: {folder}")
    periods = [(1, 500), (21, 60), (41, 60), (81, 100), (101, 500), (500, 500)]
    periods += [(i, i+99) for i in range(1, 501, 100)]
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        means={f"{i}-{j}": summarize(series, i, j) for i, j in periods},
        worst_drawdown=drawdown(series["living_standard_mean"]),
        later_drawdown=drawdown(series["living_standard_mean"], 201),
        products=goods_summary(products, dates),
        late_products=goods_summary(products, dates[-10:]))


def analyze(reference, memory, samples_file, inventory_bid=None):
    baseline = read(reference / "comparison.json")
    experiment = read(memory / "memory.json")
    samples = read(samples_file)
    if samples["manifest"] != baseline or Path(samples["root"]) != reference:
        raise ValueError("Wrong baseline sample series")
    data = {"wide": reference / "wide", "v2": reference / "both", "memory": memory}
    products = dict(wide=samples["samples"]["wide"], v2=samples["samples"]["both"])
    dates = list(range(140, 501, 10))
    result = dict(baseline=baseline["native_sha256"], experiment=experiment, product_cycles=dates, arms={})
    manifests = {"memory": experiment}
    if inventory_bid is not None:
        data["inventory_bid"] = inventory_bid
        manifests["inventory_bid"] = result["inventory_bid"] = read(inventory_bid / "inventory_bid.json")
    for mode, folder in data.items():
        checkpoint = read(folder / "checkpoint_latest.json")
        cfg = stock_config(baseline["configs"]["wide"])
        cfg.update(experimental_trade_memory=mode == "memory", experimental_no_roundtrip=mode == "v2",
                   experimental_inventory_bid_limit=mode == "inventory_bid")
        if mode in manifests:
            manifest = manifests[mode]
            if Path(manifest["reference"]) != reference or stock_config(manifest["config"]) != cfg:
                raise ValueError(f"Unrelated {mode} run")
            records = [json.loads(row) for row in (folder / "samples.jsonl").read_text().splitlines()]
            if [r["cycle"] for r in records] != list(range(10, 501, 10)):
                raise ValueError(f"Incomplete {mode} product samples")
            products[mode] = {str(r["cycle"]): r["goods"] for r in records}
        if (stock_config(checkpoint["config"]) != cfg or checkpoint["cycle"] != 500
                or checkpoint["native_basket_execution"]["selected"] != "optimized"
                or not cfg["experimental_stock_f64"] or not cfg["tce_f64"]):
            raise ValueError("Unexpected checkpoint")
        result["arms"][mode] = summarize_arm(folder, products[mode], dates)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("memory", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inventory-bid", type=Path)
    args = parser.parse_args()
    report = analyze(args.reference, args.memory, args.samples, args.inventory_bid)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
