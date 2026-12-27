"""Compare matched policy runs without pooling the exploratory seed into the replications."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

if __package__:
    from .analyze_stock_comparison import read
    from .analyze_trade_memory import summarize_arm
    from .run_inventory_pairs import CHUNK, SEEDS, TARGET, paired_configs, stock_config, stock_configs
else:
    from analyze_stock_comparison import read
    from analyze_trade_memory import summarize_arm
    from run_inventory_pairs import CHUNK, SEEDS, TARGET, paired_configs, stock_config, stock_configs


MODES = ("v2", "inventory_bid")
DATES = list(range(140, TARGET + 1, CHUNK))
LEVELS = ("living_standard_mean", "living_standard_median", "living_standard_p10",
          "fixed_basket_living_standard_mean", "production_total", "accepted_trade_count",
          "inventory_trade_volume")
SHARES = ("living_standard_gini", "aspiration_shortfall_share", "pooled_tce", "pooled_spoilage",
          "rare_goods_exchange_media_share", "value_weighted_rare_goods_monetary_share")


def effects(v2, bid):
    result = {}
    for period in ("1-500", "41-60", "101-500", "401-500"):
        a, b = v2["means"][period], bid["means"][period]
        result[period] = {
            **{k + "_pct": 100 * (b[k] / a[k] - 1) if a[k] else None for k in LEVELS},
            **{k + "_pp": 100 * (b[k] - a[k]) for k in SHARES},
        }
    for key in ("worst_drawdown", "later_drawdown"):
        result[key + "_pp"] = 100 * (bid[key]["fall"] - v2[key]["fall"])
    result["late_merchant_roles"] = (sum(bid["late_products"]["mean_merchants"])
                                     - sum(v2["late_products"]["mean_merchants"]))
    return result


def validate_manifest(manifest, previous):
    expected = {name: asdict(cfg) for name, cfg in paired_configs().items()}
    if (stock_configs(manifest["configs"]) != expected or manifest["seeds"] != list(SEEDS)
            or manifest["target"] != TARGET or manifest["chunk"] != CHUNK):
        raise ValueError("Wrong policies, seeds or schedule")
    if (previous["product_cycles"] != DATES or
            stock_config(previous["inventory_bid"]["config"]) != dict(expected[f"{SEEDS[0]}_inventory_bid"], seed=2009)):
        raise ValueError("Different exploratory design")


def product_path(products):
    path = {}
    for cycle, rows in products.items():
        if [r["id"] for r in rows if r["rare"]] != list(range(8)):
            raise ValueError(f"Unexpected rare group at {cycle}")
        total = sum(r["media"] for r in rows)
        point = path[cycle] = dict(rare_share=sum(r["media"] for r in rows[:8])/total if total else None)
        for key in ("flow", "stock"):
            point[key] = {label: sum(r[key] for r in group)/len(group)
                          for label, group in (("rare", rows[:8]), ("other", rows[8:]))}
    return path


def analyze(root, previous):
    manifest = read(root / "experiment.json")
    validate_manifest(manifest, previous)
    report = dict(experiment=manifest, product_cycles=DATES, arms={},
                  exploratory_2009=effects(*(previous["arms"][m] for m in MODES)),
                  inventory_bid_vs_v2={})
    for name, cfg in manifest["configs"].items():
        folder = root / name
        checkpoint = read(folder / "checkpoint_latest.json")
        execution = checkpoint["native_basket_execution"]
        if (stock_config(checkpoint["config"]) != stock_config(cfg) or checkpoint["cycle"] != TARGET
                or execution["selected"] != "optimized" or execution["rayon_workers"] != 8):
            raise ValueError(f"Unexpected checkpoint: {folder}")
        products = {str(n): read(folder / f"goods_{n}.json") for n in range(CHUNK, TARGET+1, CHUNK)}
        if any([row["id"] for row in rows] != list(range(cfg["goods"])) for rows in products.values()):
            raise ValueError(f"Incomplete product sample: {folder}")
        report["arms"][name] = summarize_arm(folder, products, DATES)
        report["arms"][name]["product_path"] = product_path(products)
    for seed in SEEDS:
        report["inventory_bid_vs_v2"][str(seed)] = effects(*(report["arms"][f"{seed}_{m}"] for m in MODES))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("experiment_results/inventory_bid_comparison.json"))
    args = parser.parse_args()
    result = analyze(args.root, read(args.previous))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for seed, delta in result["inventory_bid_vs_v2"].items():
        print(seed, delta["401-500"], delta["worst_drawdown_pp"])
