"""Reprice accepted transfers at each owner's own limits, including both TCE legs."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_basket_stock import digest, run_optimized
    from .audit_trade_memory import check_cycles, fork
    from .run_stock_comparison import stock_config
else:
    from audit_basket_stock import digest, run_optimized
    from audit_trade_memory import check_cycles, fork
    from run_stock_comparison import stock_config


def margins(t, a_bid, a_ask, b_bid, b_ask):
    q, rate, incoming, outgoing = t[6:]
    low, high = b_ask / (b_bid * incoming), a_bid * outgoing / a_ask
    gain_a = q*a_bid - q*rate/outgoing*a_ask
    gain_b = q*rate*b_bid - q/incoming*b_ask
    return dict(q=q, rate=rate, low=low, high=high, gain_a=gain_a, gain_b=gain_b,
                room_a=q*(high-rate), room_b=q*(rate-low),
                a_bid=a_bid, a_ask=a_ask, b_bid=b_bid, b_ask=b_ask)


def scan(engine, restricted, *, compare_turns=False):
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    native = _load_native_search_module()
    c, s = engine.config, engine.state
    inspect_turns = c.experimental_inventory_bid_limit or compare_turns
    if compare_turns:
        rare = np.zeros(c.goods, dtype=bool)
        rare[np.argsort(s.base_need[0], kind="stable")[:(c.goods + 3)//4]] = True
        tce = np.zeros(c.goods)
        dominated_tce = np.zeros(c.goods)
    results = [dict(counts=Counter(), max_midpoint_error=0., examples={}) for _ in range(2)]
    for a in range(c.population):
        for stage, stats in enumerate(results):
            run_optimized(engine, [(a, 2*stage)])
            old = s.purchase_price[a].copy()
            if stage and inspect_turns:
                opening = s.stock[a].copy()
                ask = s.sales_price[a].astype(float)
            if stage and restricted:
                np.minimum(old, s.sales_price[a], out=s.purchase_price[a])
            trace = []
            proposed, done, *_ = native.run_phenomenon_session_stage(
                runner, 2 if stage == 0 else 1, np.array([a], np.int32),
                c.goods*c.acquaintances, trace=trace)
            actual = [t for t in trace if t[3] == 0]
            if len(actual) != done or len(trace) != proposed:
                raise AssertionError("Incomplete trace")
            counts = stats["counts"]
            dominated = set() if stage and compare_turns else None
            if inspect_turns:
                np.testing.assert_array_equal(s.purchase_price[a], old)
                counts["attempt_caps"] += int(proposed == c.goods*c.acquaintances)
                if stage:
                    check_cycles(s, a, actual, counts, stats["examples"], dominated_indices=dominated,
                                 rare=rare if compare_turns else None)
            previous = None
            gain = 0.
            for index, t in enumerate(actual):
                x, slot, y = map(int, t[:3])
                if compare_turns:
                    q, rate, incoming, outgoing = t[6:]
                    flagged = dominated is not None and index in dominated
                    for good, loss in ((x, q/incoming - q), (y, q*rate/outgoing - q*rate)):
                        tce[good] += max(0., loss)
                        if flagged:
                            dominated_tce[good] += max(0., loss)
                    if flagged:
                        counts["distinct_dominated_trades"] += 1
                        counts["distinct_dominated_with_rare"] += int(rare[x] or rare[y])
                b = int(s.friend_id[a, slot])
                bid = float(s.purchase_price[a, x])
                if stage and c.experimental_inventory_bid_limit:
                    counts["limited_fills"] += int(bid > s.sales_price[a, x])
                    bid = min(bid, float(s.sales_price[a, x]))
                m = margins(t, bid, float(s.sales_price[a, y]),
                            float(s.purchase_price[b, y]), float(s.sales_price[b, x]))
                error = abs(m["rate"] - (m["high"]+m["low"])/2)
                stats["max_midpoint_error"] = max(error, stats["max_midpoint_error"])
                counts["trades"] += 1
                gain += m["gain_a"]
                if stage and compare_turns:
                    # Constant ask valuation is a diagnostic, not either party's acceptance rule.
                    change = m["q"] * (ask[x] - m["rate"] / t[9] * ask[y])
                    counts["negative_at_ask"] += int(change < 0)
                if m["gain_a"] <= 0 or m["gain_b"] <= 0 or error > 1e-10:
                    counts["nonpositive_a"] += int(m["gain_a"] <= 0)
                    counts["nonpositive_b"] += int(m["gain_b"] <= 0)
                    counts["off_midpoint"] += int(error > 1e-10)
                    stats["examples"].setdefault("check", dict(actor=a, peer=b, trade=t, margins=m))
                if previous is not None:
                    prev, pm = previous
                    if prev[0] == y and prev[2] == x and prev[1] == slot:
                        counts["same_peer_direct"] += 1
                        stats["examples"].setdefault("direct", dict(actor=a, peer=b, first=pm, second=m))
                previous = t, m
            if stage and inspect_turns and actual:
                # All trades in this phase share one fixed vector of asking prices.
                # Revalue actual stock changes independently of the trade trace.
                change = float((s.stock[a] - opening) @ ask)
                tolerance = 1e-10 * max(1., float(opening @ ask), abs(change))
                counts["active_turns"] += 1
                counts["nonpositive_turns"] += int(change <= 0)
                if compare_turns:
                    delta = s.stock[a] - opening
                    counts["negative_turns"] += int(change < 0)
                    counts["dominated_turns"] += int(delta.max() <= 1e-8 and delta.min() < -1e-8)
                counts["below_quoted_gain"] += int(change < gain - tolerance)
                stats["min_turn_gain"] = min(stats.get("min_turn_gain", change), change)
                if change <= 0 or change < gain - tolerance:
                    stats["examples"].setdefault("turn", dict(actor=a, change=change, gain=gain))
            s.purchase_price[a] = old
        run_optimized(engine, [(a, 4)])
    if compare_turns:
        np.testing.assert_allclose(s.market.periodic_tce_cost, tce, rtol=1e-10, atol=1e-8)
        results[1]["dominated_tce"] = dominated_tce.tolist()
    return dict(consumption=results[0], inventory=results[1], stock_sha256=digest(s.stock))


def main(args):
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    previous = json.loads(args.audit.read_text(encoding="utf-8"))
    checks = json.loads(args.checks.read_text(encoding="utf-8"))
    sha = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    if sha != previous["native_sha256"] or sha != checks["native_sha256"]:
        raise ValueError("Select the trade memory build")
    report = dict(native_sha256=sha, cycles={})
    for n in (40, 151, 301):
        source = load_checkpoint(args.states / f"stock_tce_wide_{n-1}")
        if source.cycle != n-1 or asdict(source.config) != stock_config(previous["config"]):
            raise ValueError("Wrong saved state")
        rows = report["cycles"][n] = {}
        for mode in ("wide", "v2", "memory", "all_roles_unprotected"):
            cfg = replace(source.config, experimental_trade_memory=mode == "memory",
                          experimental_no_roundtrip=mode == "v2")
            restricted = mode == "all_roles_unprotected"
            scan_result = scan(fork(source, cfg), restricted)
            expected = (checks if restricted else previous)["cycles"][str(n)][mode]
            if scan_result["stock_sha256"] != expected["stock_sha256"]:
                raise AssertionError("Original decision path changed")
            if not restricted:
                total = sum(scan_result[s]["counts"]["trades"] for s in ("consumption", "inventory"))
                if total != expected["metrics"]["accepted_trade_count"]:
                    raise AssertionError("Missing transactions")
            rows[mode] = scan_result
            print(n, mode, *(scan_result[s]["counts"] for s in ("consumption", "inventory")), flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("checks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", type=Path, default=Path("tmp"))
    with AwakeGuard():
        main(parser.parse_args())
