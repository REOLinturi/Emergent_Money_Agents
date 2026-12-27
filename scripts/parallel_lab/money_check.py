"""Verify the observer against actual receipts, independent CPU sums and a restart."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import (dated_receipts, day, day_trial, money_flow as flow,
                                  phenomena, resident, resident_trial)
from scripts.parallel_lab.private_nvrtc import options


def check_day(e, dev, initial, ask, roles, links, facts):
    raw, clock = day_trial.journal(dev)
    t = phenomena.receipts(raw, e.config.trade_rounding_buffer)
    _, closed = dated_receipts.order(t, dev.ordered, clock, len(initial))
    a, b, x, y = [t[k].astype(np.int64) for k in ('actor', 'peer', 'x', 'y')]
    inv = t['inventory']
    net, paid = t['x_net'], t['y_net']
    out, cost = t['x_gross'], t['y_gross']
    g = flow.G
    counted = set()

    def check(name, value):
        np.testing.assert_allclose(facts[name], value, atol=2.e-7, rtol=2.e-10, err_msg=name)
        counted.add(name)

    def products(keys, weights=None):
        return np.bincount(keys, weights=weights, minlength=g)

    for name, ids, qty, used in (('pay', y, paid, ~inv), ('direct', x, net, ~inv),
                                  ('active', x, net, inv), ('change', y, paid, inv)):
        check(name, products(ids[used]))
        check(name+'_net', products(ids[used], qty[used]))
        edges = np.unique(((a*len(initial)+b)*g+ids)[used])
        check(name+'_edges', products(edges % g))
    pair = (np.minimum(a,b)*len(initial)+np.maximum(a,b))*g
    check('pair_good', products(np.unique(np.r_[pair+x,pair+y]) % g))
    adjacent = (a[1:]==a[:-1]) & inv[1:] & inv[:-1] & (x[:-1]==y[1:])
    same = b[1:]==b[:-1]
    two = x[1:]==y[:-1]
    for side, mask in (('same', same),('other', ~same)):
        check(side+'_two', products(y[1:][adjacent & mask & two]))
        keep = adjacent & mask & ~two
        check(side+'_three', products(y[1:][keep]))
        check(side+'_centres', products(np.unique((a[1:]*g+y[1:])[keep])%g))
    check('pay_loss', products(y[~inv], (cost-paid)[~inv]))
    check('leg_loss', products(x, out-net) + products(y, cost-paid))
    check('turnover', products(x, out) + products(y, cost))
    check('turnover_value', products(x, out*ask[b, x]) + products(y, cost*ask[a, y]))
    for name, used in (('change_value', inv), ('pay_value', ~inv)):
        check(name, products(y[used], (cost*ask[a, y])[used]))
    check('pay_retail', products(y[~inv & (roles[a, y] == 11)]))
    check('chosen_retail', products(x[inv & (roles[a, x] == 11)]))
    check('unilateral', products(y[~(links[b] == a[:, None]).any(axis=1)]))
    for name, group in (('pay_people', (a*g+y)[~inv]), ('pay_distinct_peer', (b*g+y)[~inv]),
                        ('all_payees', b*g+y), ('offering', a*g+y), ('acquire', a*g+x),
                        ('supply', b*g+x)):
        check(name, products(np.unique(group) % g))
    check('pay_distinct_x', products(np.unique((y*g+x)[~inv]) // g))
    n = len(initial)
    position = (a*g+y)[~inv]

    def multiple(key, size):
        distinct = np.unique(position*size+key[~inv]) // size
        return np.flatnonzero(np.bincount(distinct) >= 2)

    many, varied = multiple(b, n), multiple(x, g)
    check('pay_diverse', products(varied % g))
    check('pay_multiple_peers', products(many % g))
    check('pay_both', products(np.intersect1d(many, varied) % g))
    debit = np.zeros_like(initial, dtype=float)
    early = np.zeros_like(debit)
    np.add.at(debit, (a[~inv], y[~inv]), cost[~inv])
    np.add.at(early, (b[~closed], y[~closed]), paid[~closed])
    prior = np.maximum(debit-early-1.e-7-1.e-9*(initial+debit+early), 0.)
    check('prior', prior.sum(axis=0))
    check('prior_value', (prior*ask).sum(axis=0))
    if counted != set(flow.DAILY) | {'pay_distinct_x'}:
        raise AssertionError('Incomplete daily audit')
    return t


def check_routes(rows, start, ask, made, result):
    """Sort all transfers by compound key on CPU, not the device hash table."""
    g = flow.G
    n = len(start)
    events = np.concatenate(rows)
    a, b, x, y = [events[k].astype(np.int64) for k in ('actor', 'peer', 'x', 'y')]
    stored = events['inventory']
    debit, give = events['y_gross'], events['x_gross']
    paid, get = events['y_net'], events['x_net']

    def by_person(pos, weights):
        return np.bincount(pos, weights=weights, minlength=g*n).reshape(n, g)

    def reversals(left, right, base):
        joint = np.concatenate(((a*g+y)*base+left, (b*g+x)*base+right,
                                (b*g+y)*base+right, ((a*g+x)*base+left)[stored]))
        keys, inv = np.unique(joint, return_inverse=True)
        sent = np.bincount(inv[:2*len(a)], np.r_[debit, give], minlength=len(keys))
        got = np.bincount(inv[2*len(a):], np.r_[paid, get[stored]], minlength=len(keys))
        return by_person(keys // base, np.minimum(sent, got))

    peer = reversals(b, a, n)
    # The countergood of a y leg is x (and conversely), also for credits.
    def items():
        all_pos = np.r_[a*g+y, b*g+x, b*g+y, (a*g+x)[stored]]
        other = np.r_[x, y, x, y[stored]]
        pos = all_pos*g + other
        size = n*g*g
        out = np.bincount(pos[:2*len(a)], np.r_[debit, give], minlength=size)
        into = np.bincount(pos[2*len(a):], np.r_[paid, get[stored]], minlength=size)
        return np.minimum(out, into).reshape(n, g, g).sum(2)

    own, supply = by_person(a*g+y, debit), by_person(b*g+x, give)
    incoming, chosen = by_person(b*g+y, paid), by_person((a*g+x)[stored], get[stored])
    issued = own+supply
    free = start+made+1.e-5*(len(rows)+made)+1.e-9*(start+incoming+chosen+issued)
    allowed = free+peer+items()
    medium = np.maximum(0., own-allowed-chosen)
    distribution = np.maximum(0., supply-allowed-incoming)
    tests = dict(issued=issued, outside=np.maximum(0., issued-free),
                 different_goods=np.maximum(0., issued-allowed), medium=medium,
                 distribution=distribution, medium_net=np.maximum(0., medium-by_person(a*g+y, debit-paid)),
                 distribution_net=np.maximum(0., distribution-by_person(b*g+x, give-get)))
    if set(tests) != set(flow.ROUTE):
        raise AssertionError('Incomplete route audit')
    for key, amount in tests.items():
        for label, src in ((key, amount), (key+'_private', amount*ask)):
            np.testing.assert_allclose(result[label], src.sum(0), atol=1.e-6, rtol=1.e-9, err_msg=label)
    return dict(medium=float(medium.sum()), distribution=float(distribution.sum()))


def fixture(cp, e, dev):
    """Two genuine chains plus same-counterparty and same-countergood returns."""
    book = flow.MoneyBook(dev)
    book.begin(e)
    # actor, peer, requested, offered, inventory phase. All amounts one.
    cases = [(3,1,4,7,0), (1,2,5,7,0), (4,5,8,9,1), (6,4,8,10,0),
             (7,8,3,11,0), (8,7,6,11,0), (9,10,2,12,0), (10,11,2,12,0)]
    start = np.ones_like(e.state.stock, dtype=float)*2
    for who, good in [(1,7), (4,8), (8,11), (10,12)]:
        start[who,good] = 0.
    book.initial_stock.set(start)
    book.initial_price.fill(1)
    book.ask.fill(1)
    qty = np.zeros(100)
    dev.pages.finished.fill(0)
    dev.back.fill(-1)
    dev.idle[0] = 1
    for a,b,x,y,stage in cases:
        dev.links[a,0] = b
        book.trace[0,0] = cp.asarray([a,1 if stage else 2,b,x,0,y,0,1,1,1,1,1,1], dtype=cp.float64)
        book.count_legs((1,),(128,), (dev.p,flow.I(flow.TAPE),flow.I(stage),cp.asarray([a],dtype=cp.int32),
            dev.idle,book.trace,book.ask,dev.pages.finished,dev.links,dev.back,book.cash,book.flags,
            book.first,book.totals,book.seen,book.ledger,book.keys,book.sent,book.got,
            np.uint64(book.size-1),book.fault,book.pair_goods))
        qty[[x,y]] += 1
    book.days.append(dict(turnover=qty))
    book.next += 1
    result = book.close_window()
    book.detach()
    for key, good in [('medium',7), ('distribution',8)]:
        expected = np.zeros(100)
        expected[good] = 1.-1.e-5-2.e-9
        np.testing.assert_allclose(result[key], expected, atol=1.e-9)
        np.testing.assert_allclose(result[key+'_net'], expected, atol=1.e-9)
    return True


def verify(cp, work):
    k = day.Kernels(cp, 8, True, True)
    conf = scaled_config(2161, 'retail', 128, 100, 100)

    def new(width):
        model = resident.fresh(conf)
        device = day.Day(cp, k, model, width=width, both=True, fast_schedule=True, device_report=True)
        return model, device

    synthetic = fixture(cp, *new(32))
    summaries = []
    for width in (1, 32):
        e, dev = new(width)
        book = flow.MoneyBook(dev, audit=True)
        evidence = []
        trades = 0
        for i in range(1, 21):
            initial = e.state.stock.astype(float)
            ask = dev.live[:, day.FIELDS.index('sales_price')].get().astype(float)
            roles = e.state.role.copy()
            links = e.state.friend_id.copy()
            if not book.days:
                start, prices, made, rows = initial, ask, np.zeros_like(initial), []
            book.begin(e)
            snap, stat = dev.step(e, full=False)
            summary = book.end(e, dev.readout.record(e, snap), stat)
            json.dumps(summary, allow_nan=False)
            rows.append(check_day(e, dev, initial, ask, roles, links, book.days[-1]))
            trades += len(rows[-1])
            made += e.state.produced_this_period
            if i % flow.WINDOW == 0:
                evidence.append(check_routes(rows, start, prices, made, book.close_window()))
            if i == 13:
                codec = resident.Archive(cp)
                where, _ = codec.save(e, dev, work/str(width))
                book.detach()
                e, dev = codec.restore(where, k)
                book.attach(dev)
        book.detach()
        if not trades:
            raise AssertionError('No observed trades')
        item = dict(width=width, days=e.cycle, restart=13, trades=trades, routes=evidence)
        if width == 1:
            control, plain = new(width)
            for _ in range(e.cycle):
                plain.step(control, full=False)
            resident.full_for_test(e, dev)
            resident.full_for_test(control, plain)
            item['arrays'] = resident_trial.audit(control, e)
            if control.history != e.history or item['arrays'] != 71:
                raise AssertionError('Observer changed the serial history')
        summaries.append(item)
    return dict(complete=True, fixture=synthetic, trials=summaries, kernel=k.sha256, observer=book.sha,
                fields=len(flow.DAILY)+1, routes=2*len(flow.ROUTE), flags=list(options(cp)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard(), TemporaryDirectory(dir=args.out.parent) as tmp:
        import cupy as cp
        doc = verify(cp, Path(tmp))
        with args.out.open('x', encoding='utf-8') as f:
            json.dump(doc, f, allow_nan=False, indent=2)
        print(doc, flush=True)


if __name__ == '__main__':
    main()
