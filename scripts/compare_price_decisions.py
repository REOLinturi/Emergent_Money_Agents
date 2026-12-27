"""Trace the first changed prices, proposals and transfers in matched trials."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_price_trials import load_series
from scripts.run_price_trials import configuration
from scripts.run_stock_comparison import stock_config

ARMS = ("control", "personal", "window", "delivery", "retail")
SAMPLES = (40, 150, 300, 490, 500)
HASHES = ("published", "attempts", "settlements")


def read(path):
    return json.loads(path.read_bytes())


def mismatch(mask):
    positions = np.flatnonzero(mask)
    return dict(first=int(positions[0])+1 if len(positions) else None, count=len(positions))


def compare_rows(left, right):
    if left.keys() != right.keys():
        raise ValueError("Mismatched columns")
    diffs = {}
    for key in left:
        a, b = left[key], right[key]
        if a.shape != b.shape or a.ndim != 1:
            raise ValueError(f"Different journal length: {key}")
        diffs[key] = (a != b) & ~(np.isnan(a) & np.isnan(b))
    return diffs


def changes(metrics_a, metrics_b, prices_a, prices_b):
    fields = compare_rows(metrics_a, metrics_b)
    prices = compare_rows(prices_a, prices_b)
    result = dict(metrics=mismatch(np.logical_or.reduce(list(fields.values()))),
                  metric_fields=len(fields),
                  changed_metrics={k: mismatch(v) for k,v in fields.items() if v.any()})
    for key in HASHES:
        parts = [f"{key}_{i}" for i in range(4)]
        for trial in (prices_a, prices_b):
            for part in parts:
                v = trial[part]
                if not ((v >= 0) & (v < 2**32) & (v == np.floor(v))).all():
                    raise ValueError(f"Invalid digest word: {part}")
        result[key] = mismatch(np.logical_or.reduce([prices[p] for p in parts]))
    result["other_diagnostics"] = {k: mismatch(v) for k,v in prices.items()
        if k != "seconds" and k.split("_")[0] not in HASHES and v.any()}
    return result


def compare_snapshots(folder_a, folder_b, cycle, configs):
    paths = [p if cycle == 500 else p/f"state_{cycle}" for p in (folder_a,folder_b)]
    meta = [read(p/"checkpoint_latest.json") for p in paths]
    if any(v["cycle"]!=cycle or stock_config(v["config"])!=stock_config(cfg) for v,cfg in zip(meta,configs)):
        raise ValueError(f"Unexpected checkpoint at {cycle}")
    files = [p/"checkpoint_latest.npz" for p in paths]
    differences = {}
    with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError("Unexpected change in array names")
        for key in a.files:
            x,y = a[key],b[key]
            if x.dtype != y.dtype or x.shape != y.shape:
                raise ValueError(f"Different storage of {key}")
            if not np.array_equal(x,y):
                differences[key] = int(np.count_nonzero(x!=y))
        return dict(arrays=len(a.files), different=differences,
                    history_matches=meta[0]["history"] == meta[1]["history"],
                    scalars_match=meta[0]["scalars"] == meta[1]["scalars"],
                    states=[digest(p) for p in files])


def audit(root, seed):
    trials, sources = {}, {}
    for arm in ARMS:
        folder = root/f"{seed}_{arm}"
        trial, verified = [read(folder/(name+".json")) for name in ("trial","verified")]
        if (stock_config(trial["config"]) != asdict(configuration(seed,arm)) or verified["cycles"] != 500
            or any(trial[k] != verified[k] for k in trial)
            or trial.get("decisions") != "blake2b-128" or trial.get("live_requested") != "1"):
            raise ValueError(f"Missing matched decision logs: {folder}")
        journals = []
        for key in ("metrics","prices"):
            path = folder/f"{key}.jsonl"
            if digest(path) != verified[key+"_sha256"]:
                raise ValueError(f"Changed file: {path}")
            journals.append(load_series(path,500))
        m,p = journals
        if not (p["live"] == 1).all() or not np.array_equal(m["accepted_trade_count"],p["trades"]):
            raise ValueError(f"Incomplete trade journal: {folder}")
        trials[arm] = (folder,m,p)
        sources[arm] = dict(binary=trial["binary"], metrics=verified["metrics_sha256"],
            prices=verified["prices_sha256"], proposals=int(m["proposed_trade_count"].sum()),
            transfers=int(p["trades"].sum()))
    if len({s["binary"] for s in sources.values()}) != 1:
        raise ValueError("Different native searches")
    contrasts = {}
    for left,right in zip(ARMS,ARMS[1:]):
        a,ma,pa = trials[left]
        b,mb,pb = trials[right]
        delta = contrasts[right+"_minus_"+left] = changes(ma,mb,pa,pb)
        if right == "retail":
            configs = [asdict(configuration(seed,k)) for k in (left,right)]
            delta["sampled_states"] = {n:compare_snapshots(a,b,n,configs) for n in SAMPLES}
    return dict(sources=sources, differences=contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/price_holdout"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[2111,2113])
    parser.add_argument("--out", type=Path, default=Path("experiment_results/price_holdout_decisions.json"))
    args = parser.parse_args()
    with AwakeGuard():
        results = {str(seed): audit(args.root,seed) for seed in args.seeds}
        _atomic_write_json(args.out,dict(scope="Per-cycle BLAKE2b-128 of ordered proposals, settlements "
            "and published reservation prices. Numerical array comparisons only at sampled states.",
            root=str(args.root),results=results))
        for seed,row in results.items():
            for pair,d in row["differences"].items():
                print(seed,pair,*(d[k] for k in (*HASHES, "metrics")))
