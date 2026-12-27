"""Replay a capped inventory session with a slightly larger diagnostic budget."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_basket_realism import run_optimized
else:
    from audit_basket_realism import run_optimized


def tail_length(trace):
    """Consecutive accepted events exchanging the same two goods in reverse."""
    count = 0
    for event in reversed(trace):
        if event[3] != 0:
            break
        if count and event[:3] != trace[-count][2::-1]:
            break
        count += 1
    return count


def scan(path):
    """Audit the normal budget, independently of the extended single-agent experiment."""
    engine = load_checkpoint(path)
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    c, s = engine.config, engine.state
    limit = c.goods*c.acquaintances
    attempts = accepted = lost_actor = repeated = consecutive = 0
    capped = []
    native = _load_native_search_module()
    for actor in range(c.population):
        run_optimized(engine, [(actor, phase) for phase in range(3)])
        before = s.stock[actor].copy()
        trace = []
        proposed, done, *_ = native.run_phenomenon_session_stage(
            runner, 1, np.array([actor], np.int32), limit, trace=trace)
        attempts += proposed
        accepted += done
        if proposed == limit:
            capped.append(dict(actor=actor, alternating_tail=tail_length(trace)))
        previous = None
        for t in trace:
            n, f, o, reason = map(int, t[:4])
            if reason:
                previous = None
                continue
            q, rate, incoming, outgoing = t[6:]
            new_n = before[n]+np.float32(q)
            new_o = max(0, before[o]-np.float32(q*rate/outgoing))
            unchanged = new_n == before[n] and new_o == before[o]
            reverse = previous == (o, f, n)
            consecutive += int(reverse)
            lost_actor += int(unchanged)
            repeated += int(unchanged and reverse)
            before[n], before[o] = new_n, new_o
            previous = (n, f, o)
        np.testing.assert_array_equal(before, s.stock[actor])
        run_optimized(engine, [(actor, 4)])
    return dict(checkpoint=str(path), saved_cycle=engine.cycle, population=c.population,
                limit=limit, attempts=attempts, accepted=accepted, immediate_reverse=consecutive,
                actor_stock_unchanged=lost_actor, reverse_and_actor_stock_unchanged=repeated,
                capped=capped, actor_stock_replay_exact=True)


def inspect_session(path, actor, extra):
    engine = load_checkpoint(path)
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    run_optimized(engine, [(i, phase) for i in range(actor) for phase in range(5)]
                  + [(actor, phase) for phase in range(3)])
    s = engine.state
    peers = s.friend_id[actor].copy()
    rows = np.r_[actor, peers]
    stocks = s.stock[rows].copy()
    trace = []
    limit = engine.config.goods*engine.config.acquaintances
    _load_native_search_module().run_phenomenon_session_stage(
        runner, 1, np.array([actor], np.int32), limit+extra, trace=trace)
    start = limit - tail_length(trace[:limit])
    if len(trace) < limit or start > limit-2:
        raise ValueError('No reverse exchange chain at the specified budget')
    need, slot, offer = map(int, trace[limit-1][:3])
    peer = int(peers[slot])
    goods = sorted([need, offer])
    local = np.ix_([0, slot+1], goods)
    world = np.ix_([actor, peer], goods)
    snapshots = {}
    pending = np.zeros_like(stocks, dtype=np.float64)
    no_pair_change = no_actor_change = 0
    last_two = []
    for i, t in enumerate(trace):
        if i in (start, limit-100, limit):
            snapshots[str(i)] = stocks[local].tolist()
        if t[3]:
            continue
        n, f, o = map(int, t[:3])
        q, rate, incoming, outgoing = t[6:]
        before = stocks[local]
        for row, good, delta in ((0, n, q), (0, o, -q*rate/outgoing),
                                 (f+1, n, -q/incoming), (f+1, o, q*rate)):
            stocks[row, good] = max(0, stocks[row, good] + np.float32(delta))
            if limit-100 <= i < limit:
                pending[row, good] += delta
        if start <= i < limit:
            after = stocks[local]
            no_actor_change += int(np.array_equal(before[0], after[0]))
            last_two.append(before)
            if len(last_two) >= 2:
                no_pair_change += int(np.array_equal(last_two[-2], after))
    np.testing.assert_array_equal(stocks[rows >= 0], s.stock[rows[rows >= 0]])
    snapshots[str(len(trace))] = stocks[local].tolist()
    baseline = np.array(snapshots[str(limit)])
    return dict(checkpoint=str(path), saved_cycle=engine.cycle, actor=actor, peer=peer,
                goods=goods, rows=[actor, peer], peer_slot=slot,
                role=s.role[world].tolist(), buy=s.purchase_price[world].tolist(),
                sell=s.sales_price[world].tolist(), limit=limit, attempts=len(trace),
                accepted_original=sum(t[3] == 0 for t in trace[:limit]),
                accepted_extra=sum(t[3] == 0 for t in trace[limit:]),
                alternating_tail=limit-start, extended_tail=tail_length(trace),
                tail_events_with_unchanged_actor_stock=no_actor_change,
                overlapping_tail_pairs_with_unchanged_both_stocks=no_pair_change,
                stocks_after_n_attempts=snapshots,
                spacing_at_limit=np.spacing(baseline.astype(np.float32)).tolist(),
                last100_physical_delta_before_roundoff=pending[local].tolist(),
                last100_booked_delta=(baseline-np.array(snapshots[str(limit-100)])).tolist(),
                last_two=trace[limit-2:limit], replay_matches_native_stock=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, action='append', required=True)
    parser.add_argument('--actor', type=int, help='Extend one session instead of scanning all surplus trades')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        if args.actor is None:
            report = dict(panels=[])
            for path in args.checkpoint:
                panel = scan(path)
                report['panels'].append(panel)
                print(json.dumps(panel), flush=True)
        else:
            if len(args.checkpoint) != 1:
                parser.error('Supply one checkpoint with --actor')
            report = inspect_session(args.checkpoint[0], args.actor, 100)
        report['native_sha256'] = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
        report['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        if args.actor is not None:
            print(json.dumps(report))
