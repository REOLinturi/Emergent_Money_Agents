"""Audit ordered decisions separately from wall-clock measurements.

The normal serial Rust reference and optimized search each run on a private
copy. Only differences are emitted; the full in-memory traces are disposable.
"""
import argparse
from dataclasses import asdict
import hashlib
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import (COUNTERS, _worker_setup, array_fields,
                                              native_binary_path, health_checks)
from emergent_money.long_run import _metrics_payload, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority, source_state
from scripts.benchmark_basket_production import clone

FIELDS = ("actor", "stage", "peer", "need", "slot", "payment", "reason",
          "score", "maximum", "quantity", "ratio", "incoming", "outgoing")


def assert_decisions(left, right):
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != len(FIELDS) or left.shape != right.shape:
        raise AssertionError(f"Different trace shapes: {left.shape} / {right.shape}")
    for start in range(0, len(left), 8192):
        a,b = (log[start:start+8192] for log in (left,right))
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError("Nonfinite attempt trace")
        unequal = a.view(np.uint64) != b.view(np.uint64)
        if unequal.any():
            i,j = np.argwhere(unequal)[0]
            raise AssertionError(f"First difference at attempt {start+i}, {FIELDS[j]}: "
                                 f"{a[i].tolist()} vs {b[i].tolist()}")


def reason_counts(rows):
    names = {-1:"no_plan", 0:"accepted", 1:"offer_too_small", 2:"supply_too_small",
             3:"capacity_too_small", 4:"need_too_small", 5:"rounding_buffer",
             6:"unbookable", 7:"actor_repurchase", 8:"peer_repurchase"}
    counts = {}
    for stage, name in [(1,"inventory"), (2,"consumption")]:
        values = rows[rows[:,1]==stage,6]
        codes, freq = np.unique(values, return_counts=True)
        if any(c not in names for c in codes):
            raise ValueError(f"Unknown rejection at {name}: {codes}")
        counts[name] = {names[c]:int(n) for c,n in zip(codes,freq)}
    if sum(sum(x.values()) for x in counts.values())!=len(rows):
        raise ValueError("Unexpected session type")
    return counts


def step(engine, mode, workers):
    engine._trace_price_attempts = True
    engine._price_attempts = None
    os.environ["EM_NATIVE_BASKET_SEARCH"] = mode
    snapshot = engine.step()
    detail = engine._native_basket_execution
    if detail["selected"] != mode or detail["rayon_workers"] != workers:
        raise ValueError(f"Wrong search path: {detail}")
    if engine._price_attempts is None:
        raise RuntimeError("Rebuild Rust with the normal-cycle attempt diagnostic")
    rows = engine._price_attempts.reshape(-1, len(FIELDS))
    if (len(rows) != snapshot.proposed_trade_count or
            np.count_nonzero(rows[:,6] == 0) != snapshot.accepted_trade_count or
            np.any(rows[1:,0] < rows[:-1,0])):
        raise AssertionError("Incomplete or reordered trace")
    return snapshot, rows


def density(rows, cfg):
    rows = rows.reshape(-1,8)
    if not len(rows) or np.any((rows[:,1]!=1)&(rows[:,1]!=2)):
        raise ValueError("Invalid session trace")
    if np.any(rows[:,6] > np.minimum(rows[:,5],rows[:,2])):
        raise ValueError("Invalid opportunity counts")
    result = {}
    for stage, name in [(1,"inventory"), (2,"consumption")]:
        r = rows[rows[:,1]==stage]
        if not len(r):
            continue
        if len(np.unique(r[:,0])) != len(r):
            raise ValueError("Multiple sessions for the same actor")
        n = len(r)*cfg.acquaintances*cfg.goods*(cfg.goods-1)
        total, offered, pay, live, positive, prepared = map(int,r[:,2:].sum(axis=0))
        if not n or max(live,total)>n:
            raise ValueError("Invalid denominator")
        result[name] = dict(sessions=len(r),prepared=prepared,cells=n,positive=total,
                            supplies=offered,payments=pay,available=live,positive_available=positive,
                            available_fraction=live/n,scored_and_available_fraction=positive/n,
                            median_available=float(np.median(r[:,5])))
    return result


def compare(left, right, workers, trace_density=False):
    if trace_density:
        right._trace_price_density = True
    before, a = step(left, "reference", workers)
    after, b = step(right, "optimized", workers)
    if getattr(left,"_price_live",False):
        raise AssertionError("Reference must not use the candidate search")
    assert_decisions(a,b)
    if before != after or _metrics_payload(before,left) != _metrics_payload(after,right):
        raise AssertionError("Different snapshot or summary metrics")
    if any(getattr(left, k) != getattr(right, k) for k in COUNTERS):
        raise AssertionError("Different flow counters")
    arrays = dict(array_fields(left.state))
    fields = dict(array_fields(right.state))
    if arrays.keys() != fields.keys():
        raise AssertionError("Different state fields")
    for key, x in arrays.items():
        y = fields[key]
        if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
            raise AssertionError(f"Different state field: {key}")
    health = health_checks(right)
    if (health["nonfinite_fields"] or health["minimum_stock"] < 0 or
            health["retailer_negative_margin_count"]):
        raise AssertionError(health)
    return dict(cycle=right.cycle, attempts=len(b), accepted=after.accepted_trade_count,
                reasons=reason_counts(b),
                density=density(right._price_density,right.config) if trace_density else None,
                trace_sha256=hashlib.sha256(memoryview(b).cast("B") if b.size else b"").hexdigest(),
                counters=len(COUNTERS), arrays=len(arrays), metrics=len(_metrics_payload(after,right)),
                prep=getattr(right,"_price_pipeline_stats",None), live=check_live(right), match=True)


def audit(path, cold_prices, count, workers, trace_density):
    left = source_state(path, cold_prices)
    right = clone(left)
    panel = dict(path=str(path), source_sha256=digest(path/"checkpoint_latest.npz"),
                 config=asdict(left.config), cold_prices=cold_prices, start=left.cycle, cycles=[])
    for _ in range(count):
        result = compare(left, right, workers, trace_density)
        panel["cycles"].append(result)
        print(path, result, flush=True)
        del left._price_attempts, right._price_attempts
    return panel


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--cold-prices", action="store_true")
    p.add_argument("--density", action="store_true")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.cycles <= 0 or args.workers <= 0:
        p.error("Expected positive workers and cycles")
    _worker_setup(args.workers)
    os.environ.pop("EM_PROFILE_BASKET", None)
    report = dict(native=digest(native_binary_path()), fields=FIELDS, priority=priority(),
                  workers=args.workers, panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            report["panels"].append(audit(path, args.cold_prices, args.cycles, args.workers, args.density))
            _atomic_write_json(args.out, report)
