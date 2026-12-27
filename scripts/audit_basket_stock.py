"""Factorial stock/round-trip audit: independent surplus ledger and ordinary cycles."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields, native_binary_path
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import _metrics_payload, load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_basket_realism import run_optimized
    from .audit_basket_roundtrip import tail_length
else:
    from audit_basket_realism import run_optimized
    from audit_basket_roundtrip import tail_length


ARMS = {'control': (False, False), 'wide': (True, False),
        'guard': (False, True), 'both': (True, True)}


def prepare(path, arm):
    e = load_checkpoint(path)
    c = e.config
    if (c.experimental_stock_f64 or c.experimental_no_roundtrip or
            c.active_acquaintances != c.acquaintances or
            not c.experimental_session_pairwise_offer_exhaustion or
            c.experimental_standardization_mode != 'none'):
        raise ValueError('Expected an unmodified full-contact pairwise basket checkpoint')
    wide, guard = ARMS[arm]
    e.config = replace(c, experimental_stock_f64=wide, experimental_no_roundtrip=guard)
    if wide:
        e.state.stock = e.state.stock.astype(np.float64)
        # A legacy checkpoint's total was reduced in f32; changing precision
        # must not show up as new inventory in the first reported delta.
        e.state.market.total_stock_previous = float(e.state.stock.sum())
    return e


def digest(array):
    return hashlib.sha256(array).hexdigest()


def balance(e, opening):
    """Accounting from recorded quantities, not a second definition of welfare."""
    s, c = e.state, e.config
    active = c.basic_round_elastic & (s.needs_level >= np.float32(c.small_needs_increase))
    extra = np.where(active, np.maximum(s.needs_level - 1, 0), 0)
    requested = s.base_need + extra[:, None] * s.market.previous_elastic_need
    flows = dict(opening=opening, production=s.produced_this_period.sum(0, dtype=np.float64),
                 consumed=(requested.astype(np.float64) - s.need).sum(0),
                 spoilage=s.spoilage.sum(0, dtype=np.float64),
                 tce=s.market.periodic_tce_cost.astype(np.float64),
                 closing=s.stock.sum(0, dtype=np.float64))
    residual = (opening + flows['production'] - flows['consumed'] - flows['spoilage']
                - flows['tce'] - flows['closing'])
    # The remaining need is rounded to zero below min_trade_quantity.
    # The reported consumption and f32 flow counters are not an exact ledger.
    return dict(by_good={k: v.tolist() for k, v in flows.items()}, residual=residual.tolist(),
                absolute_error_sum=float(np.abs(residual).sum()),
                max_error=float(np.abs(residual).max()))


def ledger(before, after, trace):
    """Row 0 is the actor, rows 1.. are peers in slot order. No netting across owners."""
    balances = before.copy()
    cast = balances.dtype.type
    flows = np.zeros_like(before, dtype=np.float64)
    previous = None
    reverse = unchanged = unchanged_both = accepted = unbookable = 0
    pair, streak, longest = None, 0, 0
    for event in trace:
        n, slot, o, reason = map(int, event[:4])
        if reason:
            unbookable += int(reason == 6)
            previous = None
            continue
        accepted += 1
        q, rate, incoming, outgoing = event[6:]
        peer = slot + 1
        reverse += int(previous == (o, slot, n))
        previous = (n, slot, o)
        current = (min(n, o), max(n, o))
        streak = streak + 1 if pair == current else 1
        pair = current
        longest = max(longest, streak)
        actor_changed = peer_changed = False
        for row, good, delta in ((0, n, q), (0, o, -q*rate/outgoing),
                                 (peer, n, -q/incoming), (peer, o, q*rate)):
            flows[row, good] += delta
            old = balances[row, good]
            balances[row, good] = max(0, old + cast(delta))
            if old != balances[row, good]:
                if row:
                    peer_changed = True
                else:
                    actor_changed = True
        unchanged += int(not actor_changed)
        unchanged_both += int(not actor_changed and not peer_changed)
    np.testing.assert_array_equal(balances, after)
    error = np.abs((after.astype(np.float64) - before) - flows)
    return dict(attempts=len(trace), accepted=accepted, immediate_reverse=reverse,
                actor_unchanged=unchanged, both_unchanged=unchanged_both,
                unbookable=unbookable, longest_same_goods=longest,
                absolute_error_sum=float(error.sum()), max_error=float(error.max()))


def scan(e, watch):
    r = LegacyCycleRunner(e)
    r._reset_cycle_state()
    s, c = e.state, e.config
    limit = c.goods * c.acquaintances
    native = _load_native_search_module()
    totals, capped, watched = {}, [], {}
    for actor in range(c.population):
        run_optimized(e, [(actor, phase) for phase in range(3)])
        peers = s.friend_id[actor]
        # An empty slot must not alias an active peer via NumPy's -1 index.
        rows = np.r_[actor, np.where(peers < 0, actor, peers)]
        valid = np.r_[True, peers >= 0]
        before = s.stock[rows]
        trace = []
        proposed, done, *_ = native.run_phenomenon_session_stage(
            r, 1, np.array([actor], np.int32), limit, trace=trace)
        after = s.stock[rows]
        after[~valid] = before[~valid]
        stats = ledger(before, after, trace)
        if (proposed, done) != (stats['attempts'], stats['accepted']):
            raise AssertionError(f'Incomplete trace for actor {actor}')
        for key, value in stats.items():
            old = totals.get(key, 0)
            totals[key] = max(old, value) if key in ('max_error', 'longest_same_goods') else old + value
        if actor in watch:
            watched[actor] = stats
        if proposed == limit:
            capped.append(dict(actor=actor, alternating_tail=tail_length(trace)))
        run_optimized(e, [(actor, 4)])
    return dict(**totals, limit=limit, capped=capped, watched=watched,
                stock_sha256=digest(s.stock), replay_exact=True)


def run(path, arm, cycles, watch, trace):
    audit = scan(prepare(path, arm), watch) if trace else None
    e = prepare(path, arm)
    results = []
    for i in range(cycles):
        opening = e.state.stock.sum(0, dtype=np.float64)
        start = perf_counter()
        snapshot = e.step()
        seconds = perf_counter() - start
        arrays = dict(array_fields(e.state))
        if not all(np.isfinite(a).all() for a in arrays.values()) or e.state.stock.min() < 0:
            raise AssertionError(f'Invalid state after cycle {e.cycle}')
        if i == 0 and audit and audit['stock_sha256'] != digest(e.state.stock):
            raise AssertionError('Standalone surplus scan differs from ordinary step')
        hashes = {name: digest(np.ascontiguousarray(a)) for name, a in arrays.items()}
        results.append(dict(metrics=_metrics_payload(snapshot, e), seconds=seconds,
                            balance=balance(e, opening),
                            array_sha256=digest(json.dumps(hashes, sort_keys=True).encode()),
                            stock_sha256=hashes['stock']))
    return dict(config=asdict(e.config), surplus=audit, cycles=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cycles', type=int, default=1)
    parser.add_argument('--watch', type=int, nargs='*', default=[])
    parser.add_argument('--arms', choices=ARMS, nargs='+', default=list(ARMS))
    parser.add_argument('--no-scan', action='store_true')
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error('Supply at least one ordinary cycle')
    os.environ['EM_NATIVE_BASKET_SEARCH'] = 'optimized'
    _worker_setup(8)
    if args.arms != ['control'] and getattr(_load_native_search_module(), 'BASKET_STOCK_ABI', 0) != 1:
        parser.error('Select the isolated stock build for experimental arms')
    report = dict(checkpoint=str(args.checkpoint), native_sha256=hashlib.sha256(
        native_binary_path().read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), arms={})
    with AwakeGuard():
        for arm in args.arms:
            result = run(args.checkpoint, arm, args.cycles, args.watch, not args.no_scan)
            report['arms'][arm] = result
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            print(arm, result['surplus'], [round(r['seconds'], 3) for r in result['cycles']], flush=True)


if __name__ == '__main__':
    main()
