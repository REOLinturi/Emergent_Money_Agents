"""Reconcile a recorded stock experiment with a second, per-exchange TCE ledger."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_basket_stock import digest, prepare, run_optimized
else:
    from audit_basket_stock import digest, prepare, run_optimized


def collect(trace, tce, actor, peers, longest):
    pair, sequence = None, []
    accepted = 0
    for event in trace:
        n, slot, o, reason = map(int, event[:4])
        if reason:
            continue
        accepted += 1
        q, rate, incoming, outgoing = event[6:]
        tce[n] += max(0., q/incoming - q)
        tce[o] += max(0., q*rate/outgoing - q*rate)
        if longest is None:
            continue
        goods = (min(n, o), max(n, o))
        if goods != pair:
            sequence = []
            pair = goods
        sequence.append((int(peers[slot]), n, o, q, q*rate/outgoing))
        if len(sequence) > longest['length']:
            longest.update(actor=actor, goods=goods, length=len(sequence), sequence=sequence)
    return accepted


def check(source, arm):
    report = json.loads(source.read_text(encoding='utf-8'))
    if hashlib.sha256(native_binary_path().read_bytes()).hexdigest() != report['native_sha256']:
        raise ValueError('Use the native build recorded in the source audit')
    expected = report['arms'][arm]['cycles'][0]
    e = prepare(Path(report['checkpoint']), arm)
    s, c = e.state, e.config
    if e.cycle + 1 != expected['metrics']['cycle']:
        raise ValueError('Input checkpoint has changed')
    r = LegacyCycleRunner(e)
    r._reset_cycle_state()
    native = _load_native_search_module()
    tce = np.zeros(c.goods, dtype=np.float64)
    longest = {'length': 0}
    count = 0
    for actor in range(c.population):
        for phase, stage in ((0, 2), (2, 1)):
            run_optimized(e, [(actor, phase)])
            trace = []
            native.run_phenomenon_session_stage(r, stage, np.array([actor], np.int32),
                                               c.goods*c.acquaintances, trace=trace)
            count += collect(trace, tce, actor, s.friend_id[actor], longest if stage == 1 else None)
        run_optimized(e, [(actor, 4)])
    if count != expected['metrics']['accepted_trade_count'] or digest(s.stock) != expected['stock_sha256']:
        raise AssertionError('Trace does not match the ordinary cycle')
    recorded = np.array(expected['balance']['by_good']['tce'])
    np.testing.assert_array_equal(recorded, s.market.periodic_tce_cost)
    if longest['length']:
        sequence = longest.pop('sequence')
        longest['trades_by_peer'] = dict(Counter(event[0] for event in sequence))
        longest['direction_changes'] = sum(a[1] != b[1] for a, b in zip(sequence, sequence[1:]))
        directions = {}
        net = Counter()
        for peer, received, paid, credit, debit in sequence:
            directions.setdefault(peer, Counter())[received] += 1
            net[received] += credit
            net[paid] -= debit
        longest['goods_received_counts_by_peer'] = directions
        longest['net_actor_stock_by_good'] = net
        longest['max_pairable_opposite_trades'] = sum(
            min(row.values()) for row in directions.values() if len(row) == 2)
    residual = np.array(expected['balance']['residual'])
    adjustment = tce - recorded
    remaining = residual - adjustment
    return dict(source=str(source), arm=arm, cycle=e.cycle+1, accepted=count, longest=longest,
                final_stock_and_count_match=True, tce_from_transfers=tce.tolist(),
                tce_minus_recorded=adjustment.tolist(), adjusted_residual=remaining.tolist(),
                original_l1=float(np.abs(residual).sum()), adjusted_l1=float(np.abs(remaining).sum()),
                adjusted_max=float(np.abs(remaining).max()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--arm', default='both')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        result = check(args.source, args.arm)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(result['longest'], result['original_l1'], result['adjusted_l1'])
