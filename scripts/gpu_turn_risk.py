"""Local-only postmortem of completed G60 days. Never submits a job or a result."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from scripts import gpu_exchange as g, gpu_pairs, gpu_relay

CAP = 10000
CODES = {-1: 'attempt_limit', -2: 'unbookable', -3: 'lock_timeout', -10: 'not_executed'}


def interruption(info):
    """Only explicit numerical evidence. A failed stage can also leave unexecuted slots."""
    item = info.get('settlement_rejection')
    if info['status'] == 'complete':
        g.need(item is None, 'Rejection in a completed job')
        return None
    g.need(info['status'] == 'interrupted', 'Use only complete or interrupted jobs')
    if item is None:
        return dict(reason='undetermined')
    day = g.integer(item['day'], 1, 3000)
    g.need(day == info['last_completed']+1, 'Wrong failed day')
    n = g.integer(item['count'], 1, 2*info['plan']['population'])
    rows = item['first']
    g.need(len(rows) == min(10, n), 'Incomplete rejection sample')
    codes, details = Counter(), []
    for row in rows:
        stage = g.integer(row['stage'], 0, 1)
        status, accepted, stale = row['status']
        g.need(type(status) is int and status in CODES, 'Unknown status code')
        g.integer(accepted, 0, CAP)
        g.integer(stale, 0, CAP-accepted)
        codes[CODES[status]] += 1
        if status == -1:
            details.append(dict(stage=stage, accepted=accepted, stale=stale,
                                other=CAP-accepted-stale))
    reasons = set(codes) - {'not_executed'}
    reason = 'undetermined'
    if reasons:
        reason = next(iter(reasons)) if len(reasons) == 1 else 'multiple'
    return dict(day=day, reason=reason, negative_slots=n, sampled=dict(codes),
                truncated=n > len(rows), limits=details)


def prefix(days, receipts, through, n):
    """The rejection day is not an observation; even partially flushed files are not enough."""
    g.need(len(days) == len(receipts) == through, 'Incomplete daily series')
    out = []
    for i, (day, money) in enumerate(zip(days, receipts, strict=True), 1):
        g.need(day['cycle'] == money['cycle'] == i == day['start']+1 and day['population'] == n
               and day['layout']['mean_friends'] == min(100, i-1), 'Wrong day or coverage')
        accepted = g.integer(day['accepted'])
        g.need(money['trades'] == accepted, 'Mismatched exchange counts')
        peak = g.integer(day['peak'], 0, CAP)
        same = g.integer(money['same_three'], 0, accepted)
        other = g.integer(money['other_three'], 0, accepted-same)
        if i >= 101:
            out.append((peak, same, other))
    return out


def scan(rows, threshold, horizon, failed):
    """One signal per qualifying day, no look-ahead; discard unknown outcome horizons."""
    g.integer(horizon, 1)
    g.integer(threshold, 1, CAP)
    alarms = [i for i, row in enumerate(rows) if row[0] >= threshold]
    # At a normal end, days without a full future are censored. A known
    # next-day failure is observed even if less than a full horizon remains.
    observed = [i for i in alarms if failed or i+horizon < len(rows)]
    hits = [i for i in observed if failed and len(rows)-i <= horizon]
    return dict(signals=len(alarms), censored=len(alarms)-len(observed),
                before_stop=len(hits), without_stop=len(observed)-len(hits),
                alerted=bool(hits) if failed and len(rows) >= horizon else None)


def summary(rows, reason):
    def typical(part):
        if not part:
            return None
        return dict(days=len(part), **{k: statistics.median(v) for k, v in
                    zip(('peak', 'same_three', 'other_three'), zip(*part), strict=True)})

    peak = max((x[0] for x in rows), default=None)
    failed = bool(reason and reason.get('limits'))
    out = dict(days=len(rows), peak=peak, all_days=typical(rows), cutoffs={})
    for k in (1500, 3000, 5000):
        above = [r for r in rows if r[0] >= k]
        out['cutoffs'][str(k)] = dict(
            at_least=typical(above), below=typical([r for r in rows if r[0] < k]),
            windows={str(h): scan(rows, k, h, failed) for h in (1, 2, 5)})
    return out


def inspect(root):
    info = g.load(root/'progress.json')
    reason = interruption(info)
    n = g.integer(info['plan']['population'], 10000, 100000)
    seed = g.integer(info['seed'], 2161, 2165)
    g.need(n in (10000, 20000, 50000, 100000) and info['plan']['save_every'] == 500,
           'Not a full G60 experiment')
    spec = g.new_job('local-diagnostic', n, action='review-new-run',
                     revision=gpu_relay.SIMULATOR, seed=seed, target=3000, money=True)
    doc = g.make_base(spec, info)
    g.need(doc['runtime'] == gpu_pairs.SOURCE and doc['sm'] in (89, 120), 'Wrong code or device')
    through = doc['through']
    g.need((through == 3000) == (doc['status'] == 'complete'), 'Ambiguous final state')

    def read(name):
        p = root/name
        g.need(p.is_file() and not p.is_symlink() and p.stat().st_size <= 64_000_000,
               'Invalid journal')
        return [g.parse(line) for line in p.read_bytes().splitlines()]

    rows = prefix(read('days.jsonl'), read('money.jsonl'), through, n)
    g.need(info == g.load(root/'progress.json'), 'Run changed while reading')
    return dict(population=n, seed=seed, sm=doc['sm'], status=doc['status'], through=through,
                rejection=reason, full_contacts=summary(rows, reason))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    roots = [r.resolve(strict=True) for r in args.run]
    g.need(not any(args.out.resolve().is_relative_to(root) for root in roots),
           'Keep diagnostics outside the source experiments')
    jobs = [inspect(root) for root in roots]
    g.need(len({(r['sm'], r['population'], r['seed']) for r in jobs}) == len(jobs),
           'Repeated experiment cell')
    out = dict(schema=1, diagnostic_only=True, first_day=101, turn_limit=CAP, runs=jobs)
    g.publish_local(args.out, out)
    for r in jobs:
        print(json.dumps({k: v for k, v in r.items() if k != 'full_contacts'}))


if __name__ == '__main__':
    main()
