"""Paired, history-fixed payment access audit. Never publish shadow decisions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .run_inventory_pairs import research_config, SEEDS
else:
    from run_inventory_pairs import research_config, SEEDS


WINDOWS = (40, 105, 130, 300, 325, 385, 410, 490)
METRICS = ("living_standard_mean", "production_total", "aspiration_shortfall_share",
           "friction_share_of_output_value", "accepted_trade_count")
SCENARIOS = ("lot", "good", "all")
FIELDS = ("actor peer x y q gross held floor removed retained cost matched".split()
          + [s + "_" + f for s in SCENARIOS for f in ("best", "sum", "disjoint", "cost")])


def step(engine, age, trace=None):
    if age == 0:
        engine._payment_access = np.zeros((6, *engine.state.stock.shape), dtype=np.float64)
    engine._payment_slot = age % 6
    engine._payment_observe = age >= 5
    efficiency = engine.state.efficiency.copy()
    metrics = _metrics_payload(engine.step(), engine)
    if not hasattr(engine, "_payment_rows"):
        raise RuntimeError("Select the isolated payment access build")
    z = engine._payment_access
    if not np.isfinite(z).all() or np.any(z < 0) or np.any(z > engine.state.stock + 1e-8):
        raise AssertionError("Invalid shadow inventory")
    if age < 5:
        return metrics, None
    data = engine._payment_rows.reshape(-1, len(FIELDS))
    r = dict(zip(FIELDS, data.T, strict=True))
    validate(r)
    if trace is not None:
        with np.load(trace) as record:
            t = record["trades"]
            t = t[~t["inventory"]]
            for a, b in zip(("actor", "peer", "x", "y", "q", "gross"),
                            ("actor", "peer", "x", "y", "x_net", "y_gross"), strict=True):
                np.testing.assert_array_equal(r[a], t[b])
            np.testing.assert_array_equal(engine.state.stock, record["closing"])
            np.testing.assert_array_equal(engine.state.market.periodic_tce_cost, record["tce"])
    a = r["actor"].astype(int)
    r["time"] = r["q"] / efficiency[a, r["x"].astype(int)]
    r["spare"] = engine._payment_spare[a]
    return metrics, r


def validate(r):
    if not all(np.isfinite(v).all() for v in r.values()):
        raise AssertionError("Nonfinite decision")
    if np.any(r["matched"] != 1):
        ids = np.flatnonzero(r["matched"] != 1)
        raise AssertionError(("Missing actual option", len(ids), {k: v[ids[0]] for k, v in r.items()}))
    q = r["q"]
    if np.any(q <= 0) or np.any(r["cost"] <= 0) or np.any(r["removed"] > r["held"]):
        raise AssertionError("Nonpositive exchange or overdraw")
    if (np.any(r["lot_best"] < r["retained"]) or np.any(r["lot_best"] < r["good_best"])
            or np.any(r["lot_best"] < r["all_best"])
            or np.any((r["removed"] == 0) & (r["retained"] < q))):
        raise AssertionError("Removing more stock improved capacity")
    for s in SCENARIOS:
        full = r[s+"_best"] >= q
        if np.any(full != (r[s+"_cost"] > 0)) or np.any(full & (r[s+"_disjoint"] < q)):
            raise AssertionError("Inconsistent full options")


def stats(r, subset, exposure):
    d = {k: v[subset] for k, v in r.items()}
    q, hours = d["q"], d["time"]
    impaired = d["retained"] < q
    values = dict(n=len(q), time=float(hours.sum()), exposed=int(exposure[0]),
                  recent_exposed=int(exposure[1]), recent_value=float(exposure[2]),
                  impaired=int(impaired.sum()), cost=float((q*d["cost"]).sum()))
    pair = d["actor"].astype(int)*30 + d["y"].astype(int)
    values["used_pairs"] = len(np.unique(pair))
    values["recent_pairs"] = len(np.unique(pair[d["removed"] > 0]))
    for s in SCENARIOS:
        best = d[s+"_best"]
        lost = best == 0
        partial = best < q
        full = ~partial
        costlier = full & (d[s+"_cost"] > d["cost"] * (1+1e-8))
        cheaper = full & (d[s+"_cost"] < d["cost"] * (1-1e-8))
        if s == "lot":
            costlier &= impaired
            cheaper &= impaired
        saving = (d[s+"_cost"] - d["cost"]) * q
        values.update({
            s+"_none": int(lost.sum()),
            s+"_time": float(hours[lost].sum()),
            s+"_short": int((lost & (d["spare"] < hours)).sum()),
            s+"_new_short": int((lost & (d["spare"] >= 0) & (d["spare"] < hours)).sum()),
            s+"_affected": len(np.unique(d["actor"][lost])),
            s+"_pairs": len(np.unique(pair[lost])),
            s+"_short_time": float(np.maximum(0., hours[lost] - np.maximum(0., d["spare"][lost])).sum()),
            s+"_incomplete": int(partial.sum()),
            s+"_mixed": int((partial & (d[s+"_disjoint"] >= q)).sum()),
            s+"_sum_short": int((d[s+"_sum"] < q).sum()),
            s+"_dearer": int(costlier.sum()),
            s+"_cheaper": int(cheaper.sum()),
            s+"_saved": float(saving[costlier].sum()),
            s+"_extra": float(-saving[cheaper].sum()),
        })
    return values


def run_window(pairs, states, trace, seed, start):
    name = f"{seed}_inventory_bid"
    source = pairs / name
    baseline = (source/"metrics.jsonl").read_bytes()
    lines = baseline.splitlines()
    folder = source if start in (40, 300, 490) else states / name
    engine = load_checkpoint(folder/f"state_{start}")
    if engine.cycle != start or engine.config != research_config(seed):
        raise ValueError("Wrong baseline")
    samples, examples = [], []
    goods = [Counter() for _ in range(engine.config.goods)]
    for age in range(min(15, 500-start)):
        n = start + age + 1
        check = trace/name/f"{n}.npz" if n <= 50 else None
        metrics, r = step(engine, age, check)
        if metrics != json.loads(lines[n-1]):
            raise AssertionError((name, n, "Wrong trajectory"))
        if r is None:
            continue
        rare = r["y"] < 8
        ex = engine._payment_exposures.reshape(-1, 3)
        row = dict(cycle=n, **{k: metrics[k] for k in METRICS})
        row["rare"] = stats(r, rare, ex[:8].sum(axis=0))
        row["common"] = stats(r, ~rare, ex[8:].sum(axis=0))
        for g, totals in enumerate(goods):
            totals.update(stats(r, r["y"] == g, ex[g]))
        samples.append(row)
        for label, cond in (("binding", r["lot_best"] == 0),
                            ("substitute", (r["retained"] < r["q"]) & (r["lot_best"] >= r["q"]))):
            cases = np.flatnonzero(rare & cond)
            if cases.size:
                i = cases[np.argmax(r["time"][cases])]
                examples.append(dict(cycle=n, label=label, **{k: float(v[i]) for k, v in r.items()}))
    return dict(seed=seed, start=start, baseline_sha256=hashlib.sha256(baseline).hexdigest(),
                cycles=samples, goods=goods, examples=examples)


def run(pairs, states, trace, out, starts):
    digest = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    result = dict(native_sha256=digest, lookback=5, seeds=SEEDS, windows={})
    if out.exists():
        result = json.loads(out.read_text())
        if digest != result["native_sha256"]:
            raise ValueError("Different audit binary")
    for start in starts:
        for seed in SEEDS:
            key = f"{seed}_{start}"
            if key in result["windows"]:
                continue
            entry = run_window(pairs, states, trace, seed, start)
            result["windows"][key] = entry
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False, indent=1), encoding="utf-8")
            tmp.replace(out)
            print(key, {arm: {k: sum(c[arm][k] for c in entry["cycles"])
                        for k in ("n", "impaired", "lot_none", "lot_new_short")}
                        for arm in ("rare", "common")}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "states", "trace", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--starts", nargs="+", type=int, choices=WINDOWS, default=WINDOWS)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(**vars(args))
