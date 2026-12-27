"""Separate repeated same-peer settlement from broad uptake, using v1 data only."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from scripts import gpu_exchange as g
from scripts import gpu_money_report as report
from scripts import gpu_pairs as pairs
from scripts import gpu_relay as relay


COUNTS = ('same_two', 'other_two', 'same_three', 'other_three', 'same_centres',
          'other_centres', 'change', 'change_edges', 'pay', 'pay_edges', 'pay_value',
          'pair_good', 'issued', 'medium', 'medium_net', 'distribution')


def groups(low):
    rare = set(range(25))
    return dict(all=range(100), g0={0}, rare=rare, rest=set(range(25, 100)),
                new=set(low)-rare)


def stats(blocks, population):
    """Deduplicate per owner/day/intermediate, never across goods or days."""
    sums = {}
    days = 0
    for block in blocks:
        if block['low'] is None:
            raise ValueError('Missing prior consumption')
        span = block['through']-block['start']+1
        days += span
        p = block['products']
        for k in range(100):
            linked = sum(p[name][k] for name in ('same_two','other_two','same_three','other_three'))
            if (linked > p['active'][k] or linked > p['change'][k] or
                    any(p[side+'_centres'][k] > min(p[side+'_three'][k], population*span)
                        for side in ('same', 'other'))):
                raise ValueError('Inconsistent intermediate counts')
        for label, goods in groups(block['low']).items():
            counts = sums.setdefault(label, dict.fromkeys(COUNTS, 0))
            for key in COUNTS:
                counts[key] += sum(p[key][j] for j in goods)

    if days <= 0:
        raise ValueError('Empty time period')
    result = {}
    ratio = report.divide
    for label, c in sums.items():
        total = sums['all']
        share = {key: ratio(v, total[key]) for key, v in c.items()}
        record = dict(counts=c, shares=share, days=days,
                      change_repeat=ratio(c['change'], c['change_edges']),
                      pay_repeat=ratio(c['pay'], c['pay_edges']),
                      same_fraction=ratio(c['same_three'], c['same_three']+c['other_three']),
                      coverage=ratio(c['medium'], c['issued']),
                      contribution=ratio(c['medium'], total['issued']))
        for side in ('same','other'):
            transitions, centres = c[side+'_three'], c[side+'_centres']
            record[side+'_per_centre'] = ratio(transitions, centres)
            record[side+'_repeat_fraction'] = ratio(transitions-centres, transitions)
            record[side+'_per_person_day'] = centres / (population*days)
            record[side+'_per_change'] = ratio(transitions, c['change'])
        result[label] = record
    return result


def summarize(base, key):
    """Only accept the intended fully checked research series from this machine."""
    if key in pairs.LAPTOP:
        job = g.read_job(base, key)
        g.need(g.encoded(job) == g.encoded(pairs.laptop_job(key)), 'Unexpected request')
        replies = g.receive(base, key)
    else:
        g.need(key in relay.PRESETS or key == relay.EXISTING, 'Unknown job')
        job, log, replies = relay.thread(base, key)
        g.need(log and log[-1]['event'] in ('sent','received'), 'Not ready')
    doc = pairs.join(replies)
    if key in pairs.LAPTOP:
        g.need((doc['population'],doc['seed']) == pairs.LAPTOP[key], 'Wrong local run')
    metadata = pairs.describe(doc, job['machine'])
    blocks = [report.block(w) for w in doc['data']['windows'] if w[0] >= 101]
    n = doc['population']
    mature = stats(blocks,n)
    for k in COUNTS:
        g.need(math.isclose(mature['all']['counts'][k], metadata['totals'][k],
                            rel_tol=1e-12, abs_tol=0.), 'Totals do not match')
    return dict(schema=1, job=key, population=n, seed=doc['seed'], machine=job['machine'],
                start=101, through=3000, series=metadata['series'], mature=mature,
                phases={str(end):stats([w for w in blocks if end-500 < w['through'] <= end], n)
                        for end in range(500,3001,500)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box', type=Path, required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.box, args.job)
    report.save(result, args.out)
    print(result['job'], result['series'])


if __name__ == '__main__':
    main()
