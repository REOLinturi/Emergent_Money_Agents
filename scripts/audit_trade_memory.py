"""Compare v2 and receipt decisions on the same wide states without changing the runs."""
import argparse
from collections import Counter
import copy
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint, save_checkpoint, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from emergent_money.state import ROLE_CONSUMER, ROLE_PRODUCER, ROLE_RETAILER

if __package__:
    from .audit_basket_stock import digest, run_optimized
    from .audit_stock_reversals import outcome, reversals
    from .run_stock_comparison import configurations
else:
    from audit_basket_stock import digest, run_optimized
    from audit_stock_reversals import outcome, reversals
    from run_stock_comparison import configurations


def refill_gap(s, actor, good, current, stock, sales, bought, inflow, sold):
    """Reconstruct the original experiment's actual inventory order (history 4, bias 1)."""
    mask = s.friend_id[actor] >= 0
    active = mask & (sold > 0)
    observed = sold[mask].sum(dtype=float)
    limit = float(s.stock_limit[actor, good])
    target = limit
    made = s.recent_production[actor, good]
    if observed >= 2:
        breadth = active.sum() / mask.sum()
        trans = s.transparency[actor, active, good].mean(dtype=float)
        supply = float(bought + inflow + made)
        scale = max(min(float(sales), float(bought + inflow)), observed, 2.)
        turnover = min(sales, supply)/max(sales, supply) if max(sales, supply) > 1e-6 else 1.
        score = trans * np.sqrt(breadth) * max(.25, float(turnover)) * min(1., observed/8.)
        if score > 1e-6:
            target += scale * score
    signal = (sales > np.float32(made-np.float32(current)) or target > limit+1e-6
              or stock < min(2*current, limit)-1e-6)
    return target-stock if signal and stock < target-current else 0.


def inspect_quotes(s, actor, trades, counts, examples, opening, activity):
    # Inspect the first v2-type reversal only. No alternative price is used in the run.
    for i, j in reversals(trades):
        a, b = trades[i], trades[j]
        x, slot, y = map(int, a[:3])
        peer = int(s.friend_id[actor, slot])
        rows = np.ix_([actor, peer], [x, y])
        buy = s.purchase_price[rows].astype(float)
        sell = s.sales_price[rows].astype(float)
        producer = s.role[rows] == ROLE_PRODUCER
        cost = 1. / s.efficiency[rows].astype(float)
        counts["actors_reversing"] += 1
        counts["actor_producer_inverted"] += int(((buy > sell) & producer)[0].any())
        counts["peer_producer_inverted"] += int(((buy > sell) & producer)[1].any())
        counts["actor_inverted_received"] += int(buy[0, 0] > sell[0, 0])
        counts["actor_inverted_paid"] += int(buy[0, 1] > sell[0, 1])
        counts["received_inverted_producer"] += int(producer[0, 0] and buy[0, 0] > sell[0, 0])
        counts["paid_inverted_producer"] += int(producer[0, 1] and buy[0, 1] > sell[0, 1])
        counts["peer_both_retailer"] += int((s.role[rows][1] == ROLE_RETAILER).all())
        counts["actor_nonproducer_inverted"] += int(((buy > sell) & ~producer)[0].any())
        counts["producer_bid_above_cost"] += int(((buy > cost*1.000001) & producer).any())
        if j == i + 1:
            counts["immediate_first"] += 1
            start = opening[y]
            sales, bought, inflow = (a0[y] for a0 in activity[:3])
            sold = activity[3][:, y].copy()
            for event in trades[:i]:
                if event[0] == y:
                    start += event[6]
                    bought += np.float32(event[6])
                    inflow += np.float32(event[6])
                elif event[2] == y:
                    start -= event[6]*event[7]/event[9]
                    sales += np.float32(event[6]*event[7])
                    sold[int(event[1])] += 1
            held = start - a[6]*a[7]/a[9]
            own_need = float(s.base_need[actor, y] + np.maximum(
                np.float32(0.), s.needs_level[actor]-np.float32(1.))*s.market.elastic_need[y])
            # b[5] is the Rust session's actual stock gap, not an estimated price.
            target = held + b[5]
            pre_gap = refill_gap(s, actor, y, own_need, start, sales, bought, inflow, sold)
            balance_only = refill_gap(s, actor, y, own_need, held, sales, bought, inflow, sold)
            sales += np.float32(a[6]*a[7])
            sold[slot] += 1
            post_gap = refill_gap(s, actor, y, own_need, held, sales, bought, inflow, sold)
            if not np.isclose(post_gap, b[5], rtol=2e-6, atol=1e-5):
                raise AssertionError(("Reconstructed order mismatch", actor, y, post_gap, b[5]))
            counts["open_before_sale" if pre_gap > 0 else
                   "opened_by_stock" if balance_only > 0 else "opened_by_activity"] += 1
            counts["after_sale_below_own_need"] += int(held < own_need-1e-4)
            counts["already_room_at_post_sale_target"] += int(start < target-own_need)
            counts["paid_under_base_reorder_before_sale"] += int(start < s.stock_limit[actor, y]-own_need)
            counts["paid_under_base_reorder_after_sale"] += int(held < s.stock_limit[actor, y]-own_need)
            counts["target_above_base_limit"] += int(target > s.stock_limit[actor, y]+1e-4)
            examples.setdefault("gap", dict(actor=actor, good=y, before=float(start), after=float(held),
                own_need=own_need, base_limit=float(s.stock_limit[actor, y]), target=float(target),
                pre_gap=float(pre_gap), balance_only=float(balance_only), post_gap=float(post_gap)))

        def viable(bids, trade, n, o):
            return (bids[1, o] / max(sell[1, n], 1e-6) * trade[8]
                    > sell[0, o] / max(bids[0, n]*trade[9], 1e-6))

        for label, bids in (("original", buy),
                            ("producer_sell", np.where(producer, np.minimum(buy, sell), buy)),
                            ("producer_cost", np.where(producer, np.minimum(buy, cost), buy))):
            fwd = viable(bids, a, 0, 1)
            rev = viable(bids, b, 1, 0)
            counts[label+"_forward"] += int(fwd)
            counts[label+"_reverse"] += int(rev)
            counts[label+"_both"] += int(fwd and rev)
        if "first_reversal" not in examples:
            examples["first_reversal"] = dict(actor=actor, peer=peer, goods=[x, y],
                buy=buy.tolist(), sell=sell.tolist(), cost=cost.tolist(),
                roles=s.role[rows].tolist(), first=a, second=b, **outcome(a, b))
        break


def audit_receipts(actor, trace, opening, minimum, mode, counts, examples):
    # Independent ledger: reconstruct each owner's net outflow since the
    # opposite transaction from the actual transfers, not the native flags.
    last = {}
    balances = opening.copy()
    accepted = 0
    sources = {}
    pair_started = {}
    previous = None
    first_difference = True
    sequence = []
    pair = None
    for event in trace:
        x, slot, y, reason = map(int, event[:4])
        if reason not in (0, 7, 8):
            continue
        q, rate, incoming, outgoing = event[6:]
        peer = slot+1
        earlier = last.get((slot, y, x))
        if earlier is not None:
            when, prev, own_after, other_after = earlier
            r = outcome(prev, event)
            cap = np.inf
            if r["actor_recovery"] <= 1+1e-12:
                cap = min(cap, max(0., own_after - balances[0, x]))
            if r["peer_recovery"] <= 1+1e-12:
                cap = min(cap, max(0., other_after - balances[peer, y])/rate)
            if mode == "memory":
                # v2 forgets both sides once either is used against another
                # good, even if it is an inflow, not a new use.
                blocked_v2 = (pair_started[x] == pair_started[y] and pair_started[x] <= when)
                if reason == 0:
                    counts["accepted_despite_v2"] += int(blocked_v2)
                    counts["replacement_at_limit"] += int(abs(q-cap) < 1e-8)
                else:
                    counts["refused_despite_v2"] += int(not blocked_v2)
                if first_difference and blocked_v2 == (reason == 0):
                    key = "first_memory_only" if blocked_v2 else "first_v2_only"
                    counts[key] += 1
                    examples.setdefault(key, dict(actor=actor, prior=prev, quote=event,
                        intervening=accepted-when, cap=float(cap), **r))
                    first_difference = False
            if reason == 0:
                counts["buybacks"] += 1
                counts["immediate"] += int(when == accepted)
                if q > cap+1e-8:
                    counts["over_replacement"] += 1
                    if mode == "memory":
                        raise AssertionError((actor, prev, event, cap))
                examples.setdefault("buyback", dict(actor=actor, prior=prev, quote=event,
                    intervening=accepted-when, cap=float(cap), **r))
            elif cap >= minimum:
                raise AssertionError(("unjustified refusal", actor, cap, event))
        elif reason:
            raise AssertionError("Refusal without a receipt")
        if reason:
            counts["actor_veto" if reason == 7 else "peer_veto"] += 1
            continue
        if previous is not None and previous[0] == y and previous[2] == x:
            dx, dy = outcome(previous, event)["actor_delta_xy"]
            party = "same" if previous[1] == slot else "other"
            counts[party+"_immediate_reverse"] += 1
            counts[party+"_immediate_dominated"] += int(max(dx, dy) <= 0 and min(dx, dy) < 0)
        previous = event
        # A proxy for possible intermediation, not identification of which
        # physical units move or whether a reseller earned a margin.
        if y in sources and sources[y] != slot:
            counts["paid_after_other_peer_receipt"] += 1
        sources[x] = slot
        if pair != (min(x, y), max(x, y)):
            sequence = []
            pair = (min(x, y), max(x, y))
        sequence.append((slot, x, y))
        counts["max_pair_streak"] = max(counts["max_pair_streak"], len(sequence))
        if (len(sequence) >= 4 and sequence[-4:-2] == sequence[-2:]
                and sequence[-1][0] != sequence[-2][0] and sequence[-1][1] == sequence[-2][2]):
            counts["two_peer_alternating_fills"] += 1
            examples.setdefault("two_peer_alternation", dict(actor=actor, last4=sequence[-4:]))
        accepted += 1
        if mode == "memory":
            # Start of this unordered pair's current run (ignoring unrelated trades).
            if pair_started.get(x) != pair_started.get(y) or x not in pair_started:
                pair_started[x] = pair_started[y] = accepted
        balances[0, x] += q
        balances[0, y] -= q*rate/outgoing
        balances[peer, x] -= q/incoming
        balances[peer, y] += q*rate
        last[slot, x, y] = (accepted, event, balances[0, y], balances[peer, x])
    return balances


def fork(source, cfg):
    engine = SimulationEngine(cfg, source.backend, copy.deepcopy(source.state))
    engine.cycle = source.cycle
    return engine


def producer_update(s, actor, old, counts, examples):
    """Observe phase 4 before later peers change this actor's stocks and flows."""
    old_role, old_bid, old_ask, old_eff, had_purchase = old
    prod = s.role[actor] == ROLE_PRODUCER
    bid, ask = s.purchase_price[actor], s.sales_price[actor]
    cost = 1. / s.efficiency[actor].astype(float)
    inv = prod & (bid > ask)
    new = inv & (old_bid <= old_ask)
    persisted = inv & (old_bid > old_ask) & (old_role == ROLE_PRODUCER)
    inherited = inv & (old_bid > old_ask) & (old_role != ROLE_PRODUCER)
    need = s.base_need[actor] + np.maximum(s.needs_level[actor]-np.float32(1.), 0)*s.market.elastic_need
    stock = s.stock[actor] + s.spoilage[actor].astype(float)
    middle = (stock > need) & (stock <= s.stock_limit[actor].astype(float)+need)
    high = stock > s.stock_limit[actor].astype(float)+need
    slow = s.sold_this_period[actor] < need
    reset = middle & slow
    oversupply = high & slow
    for label, mask in (
        ("producer_cells", prod), ("inverted", inv),
        ("old_inversion_same_role", persisted), ("old_inversion_other_role", inherited),
        ("new_inversion", new), ("new_after_role_change", new & (old_role != ROLE_PRODUCER)),
        ("new_ask_cut", new & (ask < old_ask)), ("new_bid_up", new & (bid > old_bid)),
        ("new_bid_static", new & (bid == old_bid)), ("new_cost_reset", new & reset),
        ("new_excess_markdown", new & oversupply),
        ("inverted_bid_above_cost", inv & (bid > cost*1.000001)),
        ("inverted_ask_below_cost", inv & (ask < cost*.999999)),
        ("inverted_bid_static", inv & (bid == old_bid)),
        ("inverted_no_buy", inv & ~had_purchase),
        ("inverted_stock_above_need", inv & (stock > need)),
        ("inverted_despite_purchase", inv & had_purchase),
        ("inverted_bid_static_after_learning", inv & (bid == old_bid) & (s.efficiency[actor] > old_eff)),
        ("new_no_recent_bid_update", new & (bid == old_bid) & ~had_purchase),
    ):
        counts[label] += int(np.count_nonzero(mask))
    for name, mask in (("cost_reset", new & reset), ("excess", new & oversupply)):
        if name in examples or not mask.any():
            continue
        j = int(np.flatnonzero(mask)[0])
        examples[name] = dict(actor=actor, good=j, old_role=int(old_role[j]), stock=float(stock[j]),
            limit=float(s.stock_limit[actor,j]), need=float(need[j]), had_purchase=bool(had_purchase[j]),
            sales=float(s.sold_this_period[actor,j]), own_cost=float(cost[j]),
            bid=[float(old_bid[j]), float(bid[j])], ask=[float(old_ask[j]), float(ask[j])])


def check_cycles(s, actor, actual, counts, examples, *, dominated_indices=None, rare=None):
    """Scan adjacent accepted trades. Overlapping triples are windows, not distinct loops."""
    for i, t in enumerate(actual):
        if not i:
            continue
        prev = actual[i-1]
        if prev[0] != t[2]:
            continue
        x, y = int(t[0]), int(t[2])
        if prev[2] == x and prev[1] == t[1]:
            goods = [x, y]
            role = s.role[actor, goods]
            inv = s.purchase_price[actor, goods] > s.sales_price[actor, goods]
            counts["same_immediate_consumer_inversion"] += int(((role == ROLE_CONSUMER) & inv).any())
            counts["same_immediate_producer_inversion"] += int(((role == ROLE_PRODUCER) & inv).any())
        if i < 2 or prev[2] == x:
            continue
        first = actual[i-2]
        if first[0] != prev[2] or first[2] != x:
            continue
        counts["triangle_windows"] += 1
        delta = [p[6] - q[6]*q[7]/q[9] for p, q in ((first, prev), (prev, t), (t, first))]
        if max(delta) <= 1e-8 and min(delta) < -1e-8:
            counts["triangle_dominated"] += 1
            if dominated_indices is not None:
                dominated_indices.update((i-2, i-1, i))
            if rare is not None:
                n = sum(int(rare[int(entry[0])]) for entry in (first, prev, t))
                counts[f"dominated_with_{n}_rare"] += 1
            examples.setdefault("triangle", dict(actor=actor, trades=[first, prev, t], delta=delta))


def trace_branch(engine, mode, *, bid_limit=None):
    if bid_limit not in (None, "producer", "all"):
        raise ValueError(bid_limit)
    s, c = engine.state, engine.config
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    native = _load_native_search_module()
    counts, examples = Counter(), {}
    updates, cases = Counter(), {}
    cap = c.goods*c.acquaintances
    for actor in range(c.population):
        run_optimized(engine, [(actor, phase) for phase in range(3)])
        ids = np.r_[actor, s.friend_id[actor]]
        before = s.stock[ids]
        activity = [a[actor].copy() for a in (s.recent_sales, s.recent_purchases,
                                             s.recent_inventory_inflow, s.friend_sold)]
        trace = []
        if bid_limit:
            bids = s.purchase_price[actor]
            old_bids = bids.copy()
            mask = True if bid_limit == "all" else s.role[actor] == ROLE_PRODUCER
            np.minimum(bids, s.sales_price[actor], out=bids, where=mask)
            counts["bids_limited"] += int(np.count_nonzero(old_bids > bids))
        try:
            proposed, done, *_ = native.run_phenomenon_session_stage(
                runner, 1, np.array([actor], np.int32), cap, trace=trace)
            actual = [t for t in trace if t[3] == 0]
            check_cycles(s, actor, actual, counts, examples)
        finally:
            if bid_limit:
                bids[:] = old_bids
        if len(actual) != done or len(trace) != proposed:
            raise AssertionError("Incomplete trace")
        counts["surplus"] += done
        counts["capped"] += int(proposed == cap)
        if not bid_limit:
            inspect_quotes(s, actor, actual, counts, examples, before[0], activity)
        if proposed == cap:
            pairs = Counter((int(t[0]), int(t[1]), int(t[2])) for t in actual)
            examples.setdefault("at_cap", []).append(dict(
                actor=actor, done=done, vetoes=sum(t[3] in (7, 8) for t in trace),
                distinct_peers=len({key[1] for key in pairs}),
                common=pairs.most_common(6), last_fills=actual[-6:]))
        after = audit_receipts(actor, trace, before, c.min_trade_quantity, mode, counts, examples)
        np.testing.assert_array_equal(after[ids >= 0], s.stock[ids[ids >= 0]])
        old = [a[actor].copy() for a in (s.role, s.purchase_price, s.sales_price, s.efficiency)]
        old.append(s.purchase_times[actor] > 0)
        run_optimized(engine, [(actor, 4)])
        producer_update(s, actor, old, updates, cases)
    return dict(counts=dict(counts), examples=examples, stock_sha256=digest(s.stock),
                producer_updates=dict(updates), producer_examples=cases)


def compare(source, root):
    n = source.cycle+1
    result = {}
    prior = root / "wide" / "metrics.jsonl"
    for mode in ("wide", "v2", "memory"):
        cfg = replace(source.config, experimental_no_roundtrip=mode == "v2",
                      experimental_trade_memory=mode == "memory")
        scan = trace_branch(fork(source, cfg), mode)
        e = fork(source, cfg)
        metrics = _metrics_payload(e.step(), e)
        if digest(e.state.stock) != scan["stock_sha256"]:
            raise AssertionError("Trace disagrees with ordinary step")
        if mode == "wide" and metrics != json.loads(prior.read_text().splitlines()[n-1]):
            raise AssertionError("Changed baseline")
        if n in (40, 151, 301) and mode != "memory":
            path = Path(f"experiment_results/stock_tce_3000_30_100_replay_{n}.json")
            old = json.loads(path.read_text())["cycles"][str(n)]
            reference = old["guard_off" if mode == "wide" else "guard_on"]
            if reference["metrics"] != metrics or reference["stock_hash"] != scan["stock_sha256"]:
                raise AssertionError("Changed v2 or wide replay")
        result[mode] = dict(metrics=metrics, **scan)
        print(n, mode, scan["counts"], flush=True)
    return result


def main(args):
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    cfg = configurations(2009)["wide"]
    report = dict(native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
                  config=asdict(cfg), cycles={})
    for cycle in args.cycles:
        path = args.states / f"stock_tce_wide_{cycle-1}"
        if cycle == 40:
            # Follow the example identified *before* this experiment from
            # initial conditions. End-of-turn fields exclude later trades.
            e = SimulationEngine.create(cfg)
            report["actor_2_g20"] = []
            for n in range(40):
                if n:
                    e.step()
                s = e.state
                report["actor_2_g20"].append(dict(
                    cycle=e.cycle, role=int(s.role[2, 20]),
                    cost=1. / float(s.efficiency[2, 20]),
                    bid=float(s.purchase_price[2, 20]), ask=float(s.sales_price[2, 20]),
                    sold=float(s.sold_last_period[2, 20]),
                    produced=float(s.produced_last_period[2, 20]),
                    bought=float(s.purchased_last_period[2, 20])))
        elif path.exists():
            e = load_checkpoint(path)
        else:
            e = SimulationEngine.create(cfg)
            while e.cycle < cycle-1:
                e.step()
        if e.config != cfg or e.cycle != cycle-1:
            raise ValueError("Wrong saved state")
        if not path.exists():
            path.mkdir(parents=True, exist_ok=False)
            save_checkpoint(e, path, compressed=False)
        report["cycles"][cycle] = compare(e, args.root)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", type=Path, default=Path("tmp"))
    parser.add_argument("--cycles", nargs="+", type=int, default=[151, 301, 40])
    args = parser.parse_args()
    with AwakeGuard():
        main(args)
