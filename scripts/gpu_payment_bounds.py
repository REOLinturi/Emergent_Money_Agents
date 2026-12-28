"""Bound what wider recognition of payment routes can explain in sealed G60 runs.

No simulation, mailbox updates or lot-age inference. Keep the valuation and
the accepted trades fixed. Only relax the classification of an offered good.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import gpu_exchange as g, gpu_money_report as report
from scripts.gpu_money_audit import digest, matches


DAILY = ('turnover', 'pay_net', 'change_net', 'direct_net', 'active_net', 'leg_loss',
         'pay_loss', 'stock', 'consumed', 'pay_value', 'change_value')
BLOCK = ('opening_cost', 'issued', 'medium', 'medium_net', 'medium_private', 'issued_private')


def exposure(panel, previous_close):
    """Output one vector per measure. Compute upper bounds BEFORE aggregation."""
    for key in DAILY + BLOCK:
        a = panel[key]
        shape = (10, 100) if key in DAILY else (100,)
        g.need(a.shape == shape and np.isfinite(a).all() and (a >= 0).all(), 'Bad '+key)
    g.need(previous_close.shape == (100,) and np.isfinite(previous_close).all()
           and (previous_close >= 0).all(), 'Bad prior close')
    p = panel
    cost = p['opening_cost']
    net = p['pay_net'] + p['change_net']
    loss = p['leg_loss']
    g.need((p['pay_loss'] <= loss + 1.e-7).all(), 'Payment loss exceeds total loss')
    matches(net+p['active_net']+p['direct_net']+loss, p['turnover'], 'gross conservation')
    matches(p['issued'], p['turnover'].sum(0), 'issued')
    # Only direct consumption records isolate the loss on the offered side.
    # All unallocated losses go to the offered side for a conservative ceiling.
    upper = (net+loss).sum(0)
    for high, low in ((upper, p['medium']), (p['medium'], p['medium_net']),
                      (net.sum(0), p['medium_net']), (p['issued_private'], p['medium_private'])):
        g.need((low <= high*(1.+3.e-10)+1.e-6).all(), 'Inconsistent offer bound')
    # Daily sale quotes are NOT the window-opening quotes in the route book.
    # The latter are available for *both* directions together, not just payments.
    return dict(issued=p['issued']*cost, consumed=p['consumed'].sum(0)*cost,
                stock_days=(previous_close+p['stock'][:-1].sum(0))*cost,
                medium=p['medium']*cost, medium_net=p['medium_net']*cost,
                medium_private=p['medium_private'], issued_private=p['issued_private'],
                offers_daily_private=(p['pay_value']+p['change_value']).sum(0),
                direct_pay=(p['pay_net']+p['pay_loss']).sum(0)*cost,
                offers_net=net.sum(0)*cost, offers_upper=upper*cost)


def groups(low):
    ix = np.arange(100)
    low_now = np.isin(ix, low)
    g.need(len(low) == 25 and low_now.sum() == 25, 'Bad lagged membership')
    return dict(g0=ix == 0, rare=ix < 25, new=(ix >= 25) & low_now,
                rest=(ix >= 25) & ~low_now)


def describe(items):
    def stats(name):
        def total(key, inside=True):
            return sum(np.sum(rows[key][mask[name] if inside else ~mask[name]], dtype=float)
                       for mask, rows in items)

        def share(key, other=None):
            own = total(key)
            return report.divide(own, own+total(other or key, False))

        return dict(issue_days=report.divide(total('stock_days'), total('issued')),
                    consumption_days=report.divide(total('stock_days'), total('consumed')),
                    direct_pay_share=share('direct_pay'), offers_net_share=share('offers_net'),
                    offers_daily_private_share=share('offers_daily_private'), route_share=share('medium'),
                    max_share=share('offers_upper', 'medium'),
                    max_net_share=share('offers_net', 'medium_net'),
                    max_private_share=share('issued_private', 'medium_private'))
    return {name: stats(name) for name in items[0][0]}


def analyze(root):
    progress = g.load(root/'progress.json')
    doc = g.export(g.new_job('local-only', progress['plan']['population']), root)
    g.need(doc['money'] and doc['status'] == 'complete' and doc['start'] == 1
           and doc['through'] == 3000, 'Use one uninterrupted instrumented series')
    lines = (root/'money_windows.jsonl').read_bytes().splitlines()
    g.need(len(lines) == 300, 'Missing windows')
    observations = []
    for line, (first, last, low, vectors) in zip(lines[9:], doc['data']['windows'][9:], strict=True):
        src = root/'money'/f'{last:07d}.npz'
        g.need(digest(src) == g.parse(line)['sha256'], 'Unverified product source')
        with np.load(src, allow_pickle=False) as handle:
            np.testing.assert_array_equal(handle['cycle'], np.arange(first, last+1))
            if last == 100:
                # The first eligible window starts on day 101, not on day 1.
                close = handle['stock'][-1]
                prior = handle['consumed'][-1]
                continue
            np.testing.assert_array_equal(handle['lagged_consumption'], prior)
            np.testing.assert_array_equal(np.sort(np.argsort(prior, kind='stable')[:25]), low)
            panel = {k: handle[k] for k in DAILY+BLOCK}
        row = exposure(panel, close)
        for key in ('issued', 'medium', 'medium_net', 'medium_private', 'issued_private'):
            matches(row[key], vectors[g.PRODUCTS.index(key)], key)
        for key in ('pay_value', 'consumed'):
            matches(panel[key].sum(0), vectors[g.PRODUCTS.index(key)], key)
        close, prior = panel['stock'][-1], panel['consumed'][-1]
        observations.append((groups(low), row))
    g.need(len(observations) == 290, 'Wrong interval count')
    phases = {}
    start = 0
    for end in range(500, 3001, 500):
        stop = (end-100)//10
        phases[str(end)] = describe(observations[start:stop])
        start = stop
    return dict(schema=2, seed=doc['seed'], population=doc['population'],
                series=g.sha(g.encoded(doc['data'])), days=[101, 3000],
                ledger=digest(root/'money_windows.jsonl'),
                scope='Fixed transfers, prices and receipt-side definition. No age or intent.',
                stats=describe(observations), phases=phases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run)
    report.save(result, args.out)
    print(json.dumps(result['stats']['rare'], allow_nan=False))
