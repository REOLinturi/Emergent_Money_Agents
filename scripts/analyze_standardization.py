"""Report the 2 x 2 standardization experiment, including replayed payments."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.analyze_inventory_pairs import effects
from scripts.analyze_stock_comparison import read, drawdown, summarize
from scripts.run_inventory_pairs import CHUNK, TARGET, STANDARDIZATION_SEEDS, standardization_configs
from scripts.run_stock_comparison import stock_config, stock_configs
from scripts.standardization_payments import STARTS

ARMS = ("control", "strength")
PERIODS = [(1, 500), (101, 500), (41, 60), (500, 500)]
PERIODS += [(n, n+99) for n in range(1, 500, 100)]
EXTRA = ("living_standard_p99", "living_standard_top_decile_share", "stock_value_top_decile_share",
         "production_time_value", "average_efficiency")
MONEY = {"quantity": "rare_goods_monetary_share", "value": "value_weighted_rare_goods_monetary_share",
         "media": "rare_goods_exchange_media_share"}


def fluctuations(s):
    out = {}
    for key in ("living_standard_mean", "production_total", "accepted_trade_volume"):
        x = s[key]
        smooth = np.convolve(x[100:], np.ones(10) / 10, "valid")
        out[key] = dict(
            falls={str(w): drawdown(x, 101, w) for w in (5, 10, 20)},
            log_growth_std=float(np.log(smooth[20:] / smooth[:-20]).std()))
    peak = out["living_standard_mean"]["falls"]["10"]
    for end in ("high_end", "low_end"):
        out[end] = summarize(s, peak[end]-9, peak[end])
    return out


def shares(g):
    den = g.sum(axis=1, keepdims=True)
    if np.any(den <= 0):
        raise ValueError("Undefined product share")
    return g / den


def late_products(goods):
    # The per-cycle maximum in _log_salience cancels in cross-good shares.
    # An exactly zero weight cannot be divided out.
    if np.any(goods["tce"] <= 0):
        raise ValueError("Cannot recover score before TCE weighting")
    scores = dict(goods, without_tce=goods["media"] / np.log1p(goods["tce"]))
    out = {}
    for key in (*MONEY, "merchant_value", "purity", "without_tce"):
        relative = shares(scores[key]).mean(axis=0)
        out[key] = dict(mean_shares=relative.tolist(), rare=float(relative[:8].sum()),
                        first_three=float(relative[:3].sum()), top5=np.argsort(-relative)[:5].tolist())
    for key in ("merchants", "both_ways", "flow", "stock", "merchant_value", "tce"):
        out["mean_"+key] = goods[key].mean(axis=0).tolist()
    return out


def analyze_arm(folder, cfg):
    checkpoint = read(folder / "checkpoint_latest.json")
    exe = checkpoint["native_basket_execution"]
    if (stock_config(checkpoint["config"]) != stock_config(cfg) or checkpoint["cycle"] != TARGET
            or exe["selected"] != "optimized" or exe["rayon_workers"] != 8):
        raise ValueError(f"Unexpected checkpoint: {folder}")
    raw = (folder/"metrics.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if [r["cycle"] for r in rows] != list(range(1, TARGET+1)):
        raise ValueError(f"Missing or duplicate cycles: {folder}")
    s = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    if not all(np.isfinite(v).all() for v in s.values()):
        raise ValueError(f"Nonfinite series: {folder}")
    dates = np.arange(CHUNK, TARGET+1, CHUNK)
    panel = [read(folder/f"goods_{i}.json") for i in dates]
    if any([g["id"] for g in p] != list(range(30)) or
           [g["id"] for g in p if g["rare"]] != list(range(8)) for p in panel):
        raise ValueError(f"Unexpected product panel: {folder}")
    data = {k: np.array([[g[k] for g in p] for p in panel]) for k in panel[0][0]}
    for key, index in MONEY.items():
        total = data[key].sum(axis=1)
        observed = data[key][:, :8].sum(axis=1) / np.where(total > 1e-6, total, np.inf)
        np.testing.assert_allclose(observed, s[index][dates-1], atol=1e-9, rtol=0)
    means = {}
    for i, j in PERIODS:
        z = summarize(s, i, j)
        z.update({k: float(s[k][i-1:j].mean()) for k in EXTRA})
        means[f"{i}-{j}"] = z
    out = dict(sha256=hashlib.sha256(raw).hexdigest(), means=means, swings=fluctuations(s),
               worst_drawdown=drawdown(s["living_standard_mean"]),
               later_drawdown=drawdown(s["living_standard_mean"], 201),
               late_products=late_products({k:v[-10:] for k,v in data.items()}),
               trades=int(s["accepted_trade_count"].sum()))
    return out, s


def payment_summary(samples):
    sums = {k: np.sum([row[k] for row in samples], axis=0) for k in samples[0]}
    def ratio(a, b):
        return float(a / b) if b else None
    out = {}
    for name, ids in (("rare", slice(8)), ("other", slice(8,None)), ("g0", slice(1)),
                      ("g0_g2", slice(3)), ("all", slice(None))):
        part = {k: v[ids].sum().item() for k,v in sums.items()}
        out[name] = dict(totals=part, shares={k:ratio(part[k], v.sum()) for k,v in sums.items()},
                         indispensable=ratio(part["unique"], part["n"]),
                         recent_indispensable=ratio(part["recent_unique"], part["n"]),
                         loss=ratio(part["loss"], part["n"]), new_loss=ratio(part["new_loss"],part["new"]),
                         broad_loss=ratio(part["broad_loss"],part["broad"]))
    return out


def analyze(root, payments):
    manifest = read(root/"experiment.json")
    if (stock_configs(manifest["configs"]) != {k:asdict(c) for k,c in standardization_configs().items()}
            or manifest["seeds"] != list(STANDARDIZATION_SEEDS) or manifest["target"] != TARGET
            or manifest["chunk"] != CHUNK):
        raise ValueError("Unexpected trial")
    series, arms = {}, {}
    for name, cfg in manifest["configs"].items():
        arms[name], series[name] = analyze_arm(root/name, cfg)
    out = dict(experiment=manifest, arms=arms, paired={}, mean={}, payments={})
    for seed in STANDARDIZATION_SEEDS:
        out["paired"][seed] = effects(*(arms[f"{seed}_{a}"] for a in ARMS))
    for a in ARMS:
        r = [arms[f"{seed}_{a}"]["means"] for seed in STANDARDIZATION_SEEDS]
        out["mean"][a] = {w: {k: float(np.mean([x[w][k] for x in r])) for k in v}
                          for w,v in r[0].items()}
    if payments:
        p = read(payments)
        if p["native_sha256"] != manifest["native_sha256"] or set(p["arms"]) != set(arms):
            raise ValueError("Unrelated payment audit")
        for start in sorted(STARTS):
            by_arm = {a: [] for a in ARMS}
            point = out["payments"][f"{start+6}-{start+10}"] = {}
            for name in arms:
                r = p["arms"][name][str(start)]
                if (list(map(int, r["cycles"])) != list(range(start+6,start+11))
                        or r["replayed_trades"] != series[name]["accepted_trade_count"][start:start+10].sum()):
                    raise ValueError("Wrong replay window")
                rows = list(r["cycles"].values())
                point[name] = payment_summary(rows)
                by_arm[name.split("_")[1]].extend(rows)
            for a, rows in by_arm.items():
                point[a] = payment_summary(rows)
    return out, series


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--payments", type=Path)
    args = parser.parse_args()
    report, series = analyze(args.root, args.payments)
    args.output.write_text(json.dumps(report, indent=1, allow_nan=False))
