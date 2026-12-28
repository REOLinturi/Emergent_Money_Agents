"""Bounds using completed local G60 logs only. No allocations or new runs.

A scenario is a number of slots in a budget calculation, not authorisation to
change a simulation limit. Neither the space bound nor a sample can prove a
future million-person trajectory safe.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts import gpu_exchange as g
from scripts.parallel_lab import budget, money_flow


def page_bounds(population, days):
    """Only day-end replacements release pages; all others are monotone."""
    n = g.integer(population, 103, 100000)
    if len(days) != 3000:
        raise ValueError('Need every complete day')
    lower = upper = 0
    peak_day = 0
    for start, d in enumerate(days):
        g.need(d['population'] == n and d['start'] == start and d['cycle'] == start+1
               and d['layout']['mean_friends'] == min(100,start), 'Incomplete contact calendar')
        slots = n*min(start,100)
        live = g.integer(d['page_count'], 0, min(13*slots, 8*n*100))
        # One address per person may be replaced as soon as the book fills.
        # 2 counters per good and 16 counters per page => ceil(200/16)=13.
        bound = min(13*slots, live+(n*13 if start >= 100 else 0), n*100*8)
        if live > lower:
            lower, peak_day = live, start+1
        upper = max(upper, bound)
    return dict(peak_day=peak_day, peak_closed=lower, max_intraday_bound=upper,
                pages_at_peak=lower/(n*100), pages_upper=upper/(n*100))


def log(root):
    data = json.loads((root/'result.json').read_bytes())
    plan = data['plan']
    n = g.integer(plan['population'], 103, 100000)
    g.need(data['kernel'] == g.KERNEL and plan['pages'] == 8 and plan['width'] == 512
           and plan['goods'] == plan['active'] == 100 and plan['money'] and
           data['through'] == plan['target'] == 3000 and data['start'] == 1, 'Wrong completed run')
    clocks = [json.loads(x) for x in (root/'days.jsonl').read_bytes().splitlines()]
    result = page_bounds(n, clocks)
    checkpoints = data['checkpoints']
    g.need([x['day'] for x in checkpoints] == list(range(500,3001,500)), 'Missing checkpoint')
    for record in checkpoints:
        day = record['day']
        manifest = json.loads((root/f'gpu_{day:07d}'/'manifest.json').read_bytes())
        g.need(record['sha256'] == manifest['sha256'] and
               manifest['recorded'] == clocks[day-1]['page_count'], 'Bad archive or page count')
    usage = money_flow.capacity(n) * g.number(data['money']['peak_occupancy'], 0, 1)
    g.need(math.isclose(usage, round(usage), rel_tol=0, abs_tol=.001), 'Noninteger route occupancy')
    return dict(result, population=n, seed=data['seed'], peak_keys=round(usage),
                keys_per_owner=round(usage)/n, clock_digest=g.sha((root/'days.jsonl').read_bytes()),
                first_state=checkpoints[0]['sha256'], last_state=checkpoints[-1]['sha256'],
                retained=sum(x['bytes']+x['meta'] for x in checkpoints))


def envelope(n, width, pages):
    g.integer(n, 103, 1_000_000)
    base = budget.projected(n, pages, width=width)
    cap = 1 << (n*10_000-1).bit_length()
    route = cap*24 + width*10_000*108 + n*100*184 + 64_000_000
    if n <= 100_000:
        g.need(money_flow.extra_bytes(n, width) == route, 'Observer formula changed')
    return dict(n=n, width=width, pages=pages, ordinary=base['total'],
                min_free_device=base['preflight_min_free'], additional_calendar=n*864+256_000_000,
                free_host=3_000_000_000+47_500*n, six_generations_guard=(
                    7*(26_000*n+28*n*100+132*pages*n*100+24_000_000)+2_000_000_000),
                money_capacity=cap, money_added=route,
                fits_id_encoding=n <= 131_072, fits_ledger_int32=cap < 2**31,
                inside_population_guard=n <= 100_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    records = [log(path) for path in args.paths]
    ids = {x['last_state'] for x in records}
    g.need(len(ids) == len(records), 'Repeated terminal checkpoint')
    cases = [envelope(n, w, p) for n in (100_000, 1_000_000)
             for w in (512,2048,4096) for p in (6,8)]
    print(g.publish_local(args.out, dict(scope=__doc__, schema=1, runs=records, scenarios=cases)))


if __name__ == '__main__':
    main()
