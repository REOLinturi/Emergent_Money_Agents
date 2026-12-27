"""Aggregate independent snapshot comparisons, never infer a cumulative welfare loss."""
import argparse
from collections import Counter
import json
from pathlib import Path


def combine(rows):
    result = Counter()
    for r in rows:
        result.update(r)
    return dict(result)


def rates(row, total):
    def pct(a, b):
        return 100 * row[a] / row[b] if row[b] else None
    return dict(
        use_pct=100 * row["n"] / total["n"],
        impaired_pct=pct("impaired", "n"),
        lost_pct=pct("lot_none", "n"),
        lost_per_10000=10000 * row["lot_none"] / total["n"],
        lost_given_stock_pct=pct("lot_pairs", "recent_exposed"),
        paid_given_stock_pct=pct("recent_pairs", "recent_exposed"),
        lost_full_pct=pct("lot_incomplete", "n"),
        lost_time_pct=pct("lot_time", "time"),
        lost_time_share_pct=100 * row["lot_time"] / total["time"],
        share_of_binding_time_pct=100 * row["lot_time"] / total["lot_time"] if total["lot_time"] else None,
        time_per_holding=row["lot_time"] / row["recent_exposed"] if row["recent_exposed"] else None,
        time_per_10000_ask=10000 * row["lot_time"] / row["recent_value"] if row["recent_value"] else None,
        dearer_if_substitutable_pct=(100 * row["lot_dearer"] / (row["impaired"] - row["lot_incomplete"])
                                     if row["impaired"] > row["lot_incomplete"] else None),
        no_good_pct=pct("good_none", "n"),
        all_recent_pct=pct("all_none", "n"),
        short_pct=pct("lot_short", "lot_none"),
    )


def summarize(windows):
    samples = [c for w in windows for c in w["cycles"]]
    groups = {g: combine(c[g] for c in samples) for g in ("rare", "common")}
    groups["all"] = combine(groups.values())
    for i in range(len(windows[0]["goods"])):
        groups[f"g{i}"] = combine(w["goods"][i] for w in windows)
    for group in ("rare", "common"):
        g = groups[group]
        if g["lot_pairs"] > g["recent_pairs"] or g["recent_pairs"] > g["recent_exposed"]:
            raise ValueError("Counts exceed holdings")
        subset = range(8) if group == "rare" else range(8, len(windows[0]["goods"]))
        for field in ("n", "lot_none", "lot_pairs", "recent_exposed", "lot_new_short"):
            if g[field] != sum(groups[f"g{i}"][field] for i in subset):
                raise ValueError("Per-good and per-cycle counts disagree")
    return dict(cycles=len(samples),
                means={k: sum(c[k] for c in samples)/len(samples) for k in samples[0]
                       if k not in ("rare", "common", "cycle")},
                groups=groups, rates={g: rates(row, groups["all"]) for g, row in groups.items()})


def report(data):
    windows = list(data["windows"].values())
    result = {"total": summarize(windows)}
    for w in sorted(windows, key=lambda x: (x["start"], x["seed"])):
        key = str(w["seed"]) + "_" + str(w["start"])
        result[key] = summarize([w])
    for start in sorted({w["start"] for w in windows}):
        result[f"both_{start}"] = summarize([w for w in windows if w["start"] == start])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = report(json.loads(args.input.read_text()))
    print("seed_start  LS    rare pay%    no lot substitute% (r/c)    per holder% (r/c)    time% (r/c)")
    for name, row in result.items():
        vals = row["rates"]
        print(name, *(f"{v:.4f}" for v in [
            row["means"]["living_standard_mean"], vals["rare"]["use_pct"],
            *(vals[g][k] for k in ("lost_pct", "lost_given_stock_pct", "lost_time_pct")
              for g in ("rare", "common"))]))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
