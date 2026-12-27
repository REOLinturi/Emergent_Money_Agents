"""Reproduce local decisions and estimate cross-turn dependencies offline."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import (
    _new_contact, _worker_setup, compare_states, native_binary_path, native_events,
)
from emergent_money.analytics import (
    _compute_fixed_basket_living_standard_values, _compute_living_standard_values,
)
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def small_engine():
    return SimulationEngine.create(SimulationConfig(
        population=4, goods=2, acquaintances=2, active_acquaintances=2,
        demand_candidates=2, supply_candidates=2, experimental_native_stage_math=True,
        experimental_agent_basket_planning=True, experimental_session_replan_after_trade=True,
    ))


def trade_example(first):
    engine = small_engine()
    s = engine.state
    s.friend_id[0] = [1 if first else -1, 2]
    s.friend_id[1:, 0] = 0
    s.need[:] = s.stock[:] = 0
    s.need[0, 0] = 10
    s.needs_level[0] = 10
    s.stock[0, 1] = 100
    s.stock[1, 0] = s.base_need[1, 0] + 1.1
    s.stock[2, 0] = 100
    s.transparency[:] = .75
    s.role[:] = 11
    s.stock_limit[:] = 100
    s.purchase_price[:] = .9
    s.sales_price[:] = 1.
    s.purchase_price[0, 0] = s.purchase_price[1:, 1] = 2.
    s.sales_price[0, 0] = s.sales_price[1:, 1] = 2.1
    s.purchase_price[1, 0] = .45
    s.sales_price[1, 0] = .5
    before = s.stock.copy()
    trace = []
    _load_native_search_module().run_phenomenon_session_stage(
        LegacyCycleRunner(engine), 2, np.array([0], np.int32), 4, trace=trace)
    return dict(trace=trace, unmet=float(s.need[0, 0]), sold=s.sold_this_period.tolist(),
                stock_debits=(before - s.stock).tolist(), tce=s.market.periodic_tce_cost.tolist())


def examples():
    engine = small_engine()
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    peer = _new_contact(0, engine.config, engine.cycle, engine.state.friend_id[0])
    native_events(engine, [(0, 2)])
    native_list = engine.state.friend_id.tolist()
    python = small_engine()
    LegacyCycleRunner(python)._add_random_friend(0)
    return dict(native_draw=peer, after_native_renewal=native_list,
                after_python_renewal=python.state.friend_id.tolist(),
                both_peers=trade_example(True), second_peer_only=trade_example(False))


def welfare(engine):
    """Reconstruct this period's requested basket from the pre-close weights."""
    s, c = engine.state, engine.config
    extra = np.where((s.needs_level >= np.float32(c.small_needs_increase)) & c.basic_round_elastic,
                     s.needs_level - 1, 0).astype(np.float32)
    fulfilled = np.maximum(s.base_need + extra[:, None] * s.market.previous_elastic_need - s.need, 0)
    realized = fulfilled.sum(axis=1, dtype=np.float64) / s.base_need.sum(axis=1, dtype=np.float64)
    fixed = np.min(fulfilled.astype(np.float64) / s.base_need, axis=1)
    reported = _compute_living_standard_values(state=s, backend=engine.backend, config=c)
    reported_fixed = _compute_fixed_basket_living_standard_values(state=s, backend=engine.backend)
    def diff(a, b):
        return dict(reported_mean=float(a.mean()), reconstructed_mean=float(b.mean()),
                    mean_abs_gap=float(np.abs(a-b).mean()), max_abs_gap=float(np.abs(a-b).max()),
                    agents_abs_gap_over_001=int(np.count_nonzero(np.abs(a-b) > .01)))
    return dict(volume=diff(reported, realized), fixed=diff(reported_fixed, fixed),
                inventory_inflow_over_purchases=float(s.recent_inventory_inflow.sum(dtype=np.float64) /
                                                      max(1., s.recent_purchases.sum(dtype=np.float64))),
                agents_above_one_below_activation=int(np.count_nonzero(
                    (s.needs_level > 1) & (s.needs_level < np.float32(c.small_needs_increase)))),
                late_sales_share=float((s.sold_this_period - s.sold_last_period).sum(dtype=np.float64) /
                                       max(1., s.sold_this_period.sum(dtype=np.float64))),
                late_purchases_share=float((s.purchased_this_period - s.purchased_last_period).sum(dtype=np.float64) /
                                           max(1., s.purchased_this_period.sum(dtype=np.float64))))


def schedule(turns, width):
    """Offline row conflicts in reference order. Global sums need ordered replay."""
    valid = independent = depth = 0
    for start in range(0, len(turns), width):
        batch = turns[start:start+width]
        published = set()
        levels = []
        for i, (reads, writes) in enumerate(batch):
            valid += published.isdisjoint(reads)
            independent += published.isdisjoint(reads) and all(
                writes.isdisjoint(prev_r) for prev_r, _ in batch[:i])
            predecessors = [levels[j] for j, (prev_r, prev_w) in enumerate(batch[:i])
                            if not prev_w.isdisjoint(reads) or not writes.isdisjoint(prev_r)]
            levels.append(1 + max(predecessors, default=0))
            published.update(writes)
        depth += max(levels)
    return dict(width=width, turns=len(turns), no_earlier_write_to_read=valid,
                independent_of_every_predecessor=independent, ordered_layers=depth,
                equal_work_parallelism=len(turns)/depth)


def disjoint_batches(turns):
    """Consecutive turns, treating every possible read as a potential write."""
    groups = 0
    occupied = set()
    for reads, _ in turns:
        if not occupied or not occupied.isdisjoint(reads):
            occupied.clear()
            groups += 1
        occupied.update(reads)
    return dict(groups=groups, turns_per_group=len(turns)/groups)


def audit_cap(s, c, a, late, counts):
    """Reconstruct f32 phase 0 and change one term at a time, never the state."""
    need = s.base_need[a] + max(s.needs_level[a] - np.float32(1), 0)*s.market.elastic_need
    excess = s.stock[a] - need*np.float32(c.max_needs_increase)
    cap = np.float32(c.stock_limit_multiplier)*((s.sold_this_period[a] - s.sold_last_period[a]) + need)
    negative = (excess >= 0) & (s.recent_sales[a] > excess) & (cap < 0)
    penalty = -float((cap[negative]*s.sales_price[a, negative]).sum(dtype=np.float64))
    counts['goods_with_negative_cap_used'] += int(negative.sum())
    counts['actors_affected'] += int(negative.any())
    counts['penalty_over_one_period'] += int(penalty > c.cycle_time_budget)
    counts['total_penalty_in_periods'] += penalty/c.cycle_time_budget
    eff = np.maximum(s.efficiency[a], np.float32(1e-6))
    price = s.purchase_price[a]
    cost = np.where(s.recent_purchases[a] > need, price*need, need/eff)
    total = np.add.accumulate(cost, dtype=np.float32)[-1]
    values = np.where(
        excess < 0,
        np.where(s.purchased_last_period[a] > -excess, excess*price, excess/eff),
        np.minimum(excess, need*np.float32(c.max_needs_increase))*np.minimum(price, np.float32(1)/eff))
    debt = float(s.period_time_debt[a])
    period = np.float32(c.cycle_time_budget)
    up, down = np.float32(c.max_needs_increase), np.float32(c.max_needs_reduction)

    def level(limit):
        valued = np.where((excess >= 0) & (s.recent_sales[a] > excess),
                          np.minimum(excess, limit)*s.sales_price[a], values)
        net = np.add.accumulate(np.r_[period, valued], dtype=np.float32)[-1]
        ratio = (total + net)/total if total > 1e-6 else np.float32(1)
        if ratio < down or s.period_failure[a]:
            step = down
        elif debt > (1-float(up))*float(period) and ratio > up:
            step = up
        elif ratio > np.float32(c.lifestyle_promotion_threshold):
            step = np.float32(c.small_needs_increase)
        else:
            step = np.float32(c.small_needs_reduction)
        return np.float32(1) if debt < -float(period) else max(np.float32(1), s.needs_level[a]*step)

    actual = level(cap)
    carried = np.float32(c.stock_limit_multiplier)*((s.sold_this_period[a]+late-s.sold_last_period[a])+need)
    for mode, bound in [('nonnegative', np.maximum(cap, 0)), ('plus_late_sales', carried)]:
        alt = level(bound)
        counts[mode+'_raises_level'] += int(alt > actual)
        counts[mode+'_lowers_level'] += int(alt < actual)
        counts[mode+'_reverses_cut_to_rise'] += int(actual < s.needs_level[a] < alt)
    return actual


def quote_inputs(s, c, a):
    """Mirror basket_score_inputs by slot. No stock, quantity or global standard."""
    peers = s.friend_id[a]
    slots = np.flatnonzero(peers >= 0)
    ids = peers[slots]
    reverse = s.friend_id[ids] == a
    present = reverse.any(axis=1)
    incoming = s.transparency[a].copy()
    outgoing = np.full_like(incoming, c.initial_transparency)
    outgoing[slots[present]] = s.transparency[ids[present], reverse[present].argmax(axis=1)]
    prices = np.stack((s.role[peers], s.purchase_price[peers].view(np.int32),
                       s.sales_price[peers].view(np.int32), incoming.view(np.int32),
                       outgoing.view(np.int32)), axis=1)
    prices[peers < 0] = 0
    own = (s.role[a].copy(), s.purchase_price[a].view(np.int32).copy(), s.sales_price[a].view(np.int32).copy())
    return own, peers.copy(), prices


def compare_quotes(before, after, counts):
    own, ids, quotes = before
    new_own, now, new_quotes = after
    changed = (ids != now) | np.any(quotes != new_quotes, axis=(1, 2))
    if any(not np.array_equal(old, new) for old, new in zip(own, new_own)):
        changed[:] = True
    counts['actors_unchanged'] += int(not changed.any())
    counts['union_live_slots'] += int(np.count_nonzero((ids >= 0) | (now >= 0)))
    counts['changed_slots'] += int(changed.sum())


def has_alternative(s, c, actor, ids, stock, effective, event):
    """Apply the same pair's positive score, live caps and rounding at rejection."""
    need, rejected, offer = map(int, event[:3])
    eps = np.float32(1e-6)
    own = float(stock[0, offer]) - float(effective[0, offer])
    if stock[0, offer] <= effective[0, offer] + np.float32(1):
        return False
    slots = np.flatnonzero((ids >= 0) & (np.arange(len(ids)) != rejected))
    peers = ids[slots]
    limit = np.where(s.role[peers, offer] == 11, s.stock_limit[peers, offer], effective[1+slots, offer])
    possible = ((stock[slots+1, need] > effective[slots+1, need] + np.float32(1)) &
                (stock[slots+1, offer] < limit - np.float32(1)))
    for slot, p, bound in zip(slots[possible], peers[possible], limit[possible]):
        incoming = s.transparency[actor, slot, need]
        reverse = np.flatnonzero(s.friend_id[p] == actor)
        outgoing = (s.transparency[p, reverse[0], offer] if reverse.size
                    else np.float32(c.initial_transparency))
        buy, sell = s.purchase_price[p, offer], s.sales_price[p, need]
        mb, ms = s.purchase_price[actor, need], s.sales_price[actor, offer]
        if buy / max(sell, eps) * incoming <= ms / max(mb * outgoing, eps):
            continue
        rate = (float(sell) / max(float(buy) * float(incoming), float(eps))
                + float(mb) * float(outgoing) / max(float(ms), float(eps))) / 2
        capacity = (float(bound - stock[slot+1, offer]) if s.role[p, offer] == 11
                    else float(bound) - float(stock[slot+1, offer]))
        quantity = min(own * float(outgoing) / max(rate, float(eps)), event[5],
                       (float(stock[slot+1, need]) - float(effective[slot+1, need])) * float(incoming),
                       capacity / max(rate, float(eps)))
        if (quantity > c.min_trade_quantity and
                float(np.float32(quantity - c.trade_rounding_buffer)) >= c.min_trade_quantity):
            return True
    return False


def observe_session(runner, actor, deal, counts, writes):
    s, c = runner.state, runner.config
    ids = s.friend_id[actor].copy()
    rows = np.r_[actor, ids]
    stock = s.stock[rows].copy()
    effective = s.base_need[rows] + np.maximum(s.needs_level[rows, None]-1, 0)*s.market.elastic_need
    trace = []
    attempts, accepted, *_ = _load_native_search_module().run_phenomenon_session_stage(
        runner, deal, np.array([actor], np.int32), c.goods*c.acquaintances, trace=trace)
    counts['attempts'] += attempts
    counts['accepted'] += accepted
    counts['sessions_at_attempt_limit'] += int(attempts == c.goods*c.acquaintances)
    for t in trace:
        need, slot, offer, reason = map(int, t[:4])
        if reason:
            counts['rejected'] += 1
            counts['rejected_with_other_viable_peer'] += int(
                has_alternative(s, c, actor, ids, stock, effective, t))
            continue
        writes.add(int(ids[slot]))
        q, rate, incoming, outgoing = t[6:]
        if deal == 1:
            stock[0, need] += np.float32(q)
        else:
            residual = float(np.float32(t[5])-np.float32(q))
            counts['delivered_units'] += q
            if 0 < residual < np.float32(c.min_trade_quantity):
                counts['small_residuals'] += 1
                counts['small_residual_units'] += residual
        stock[0, offer] = max(0, stock[0, offer] - np.float32(q*rate/max(outgoing, float(np.float32(1e-6)))))
        stock[slot+1, need] = max(0, stock[slot+1, need] - np.float32(q/max(incoming, float(np.float32(1e-6)))))
        stock[slot+1, offer] += np.float32(q*rate)
    live = rows >= 0
    np.testing.assert_array_equal(stock[live], s.stock[rows[live]])
    assert len(trace) == attempts and sum(t[3] == 0 for t in trace) == accepted


def run_optimized(engine, events):
    native_events(engine, events, score_lookahead=1,
                  search_options=dict(target_cache=True, score_precision=32, packed_scores=True))


def measure(path, actors, full_valuation=False):
    engine = load_checkpoint(path)
    c, s = engine.config, engine.state
    if not (c.experimental_session_replan_after_trade and c.experimental_session_replan_passes == 1
            and c.experimental_standardization_mode == 'none' and c.active_acquaintances == c.acquaintances
            and c.experimental_session_pairwise_offer_exhaustion and 0 < actors <= c.population):
        raise ValueError('This audit requires full-contact pairwise single-pass basket checkpoints without external standards')
    snapshot = welfare(engine)
    late = s.sold_this_period - s.sold_last_period
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    turns = []
    consumption, surplus, caps = Counter(), Counter(), Counter()
    quotes = Counter(batch_width=16)
    renewals = 0
    for a in range(actors):
        if a % 16 == 0:
            initial = [quote_inputs(s, c, i) for i in range(a, min(a+16, actors))]
        compare_quotes(initial[a % 16], quote_inputs(s, c, a), quotes)
        peers = s.friend_id[a].copy()
        reads = {a, *(int(p) for p in peers if p >= 0)}
        writes = {a}
        predicted = audit_cap(s, c, a, late[a], caps)
        native_events(engine, [(a, 0)])
        np.testing.assert_equal(predicted, s.needs_level[a])
        observe_session(runner, a, 2, consumption, writes)
        candidate = _new_contact(a, c, engine.cycle, peers)
        if candidate >= 0:
            reads.add(candidate)
            if a not in s.friend_id[candidate]:
                writes.add(candidate)
                renewals += 1
        native_events(engine, [(a, 2)])
        np.testing.assert_array_equal(peers, s.friend_id[a])
        if candidate >= 0:
            assert a in s.friend_id[candidate]
        observe_session(runner, a, 1, surplus, writes)
        native_events(engine, [(a, 4)])
        assert writes <= reads
        turns.append((reads, writes))
    oracle = load_checkpoint(path)
    LegacyCycleRunner(oracle)._reset_cycle_state()
    run_optimized(oracle, [(a, phase) for a in range(actors) for phase in range(5)])
    errors = compare_states(engine, oracle)['mismatches']
    if errors:
        raise RuntimeError(errors)
    assert consumption['accepted'] + surplus['accepted'] == oracle._accepted_trade_count
    assert consumption['attempts'] + surplus['attempts'] == oracle._proposed_trade_count
    del oracle
    extra = {}
    if full_valuation:
        total, last = caps.copy(), Counter()
        if actors*2 > c.population:
            raise ValueError('Require non-overlapping first and last groups')
        for a in range(actors, c.population):
            current = Counter()
            predicted = audit_cap(s, c, a, late[a], current)
            run_optimized(engine, [(a, phase) for phase in range(5)])
            np.testing.assert_equal(predicted, s.needs_level[a])
            total.update(current)
            if a >= c.population-actors:
                last.update(current)
        extra = dict(valuation_all_turns=total, valuation_last_group=last)
    return dict(checkpoint=str(path), cycle=engine.cycle, config=asdict(c), actors=actors,
                welfare_at_saved_close=snapshot, renewal_writes_on_other_agent=renewals,
                consumption=consumption, surplus=surplus, valuation=caps, static_quote_inputs=quotes,
                disjoint_batches=disjoint_batches(turns), arrays_and_trade_counts_match_optimized=True,
                mean_read_rows=float(np.mean([len(r) for r, _ in turns])),
                mean_write_rows=float(np.mean([len(w) for _, w in turns])),
                batches=[schedule(turns, width) for width in dict.fromkeys((2, 4, 8, 16, 32, 64, actors))],
                **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', type=Path, required=True)
    parser.add_argument('--actors', type=int, default=512)
    parser.add_argument('--full-valuation', action='store_true',
                        help='Also check aspiration decisions for all remaining agents, without closing the market')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report = dict(scope='Offline diagnostics on normal-reset prefixes. Equal-cost row dependency estimates exclude ordered totals, hardware contention, validation and replay costs.',
                      native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      examples=examples(), panels=[])
        for path in args.checkpoint:
            panel = measure(path, args.actors, args.full_valuation)
            report['panels'].append(panel)
            print(json.dumps({k: v for k, v in panel.items() if k != 'config'}), flush=True)
            gc.collect()
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
