"""Export just the validated repeated inventory-pass measurements, never owner rows."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def summary(data):
    if (data['physical_gpus'] != 1 or data['variant'] != 'delta' or data['priority'] != 64
            or data['width'] not in (512,4096) or data['journal_budget'] != 128
            or data['capacity'] != 3072 or data['seed'] != 2281 or not data['folded']):
        raise ValueError('Different inventory replay')
    rows = []
    for r in data['rows']:
        cfg, trials = r['config'], r['timings']
        if (len(trials) != 3 or r['policy'] != 'colour' or cfg['population'] != 10_000
                or r['population'] != r['copies'] * cfg['population'] or
                any(cfg[k] != 100 for k in ('goods', 'acquaintances', 'active_acquaintances',
                                              'demand_candidates', 'supply_candidates'))):
            raise ValueError('Wrong fixture')
        stats = []
        for t in trials:
            if (not 0 < t['seconds'] < math.inf or not 0 <= t['max_share'] <= 1
                    or not 0 < t['sales'] <= t['posts'] <= 2*t['sales']
                    or t['sales'] + t['stale'] > t['total_attempts']):
                raise ValueError('Failed balance or incomplete timing')
            stats.append({k:t[k] for k in ('seconds','sales','stale','total_attempts',
                                            'posts','max_attempts','max_residual','max_share')})
        if r['median'] != median(t['seconds'] for t in stats):
            raise ValueError('Median mismatch')
        rows.append(dict(source=r['source'], day=r['start'], population=r['population'],
                         groups=r['graph']['groups'], copies=r['copies'], timings=stats,
                         allocated=r['allocated'], median=r['median']))
    if sorted(r['population'] for r in rows) != [100_000,1_000_000] or rows[0]['source'] != rows[1]['source']:
        raise ValueError('Unmatched populations')
    times = {r['population']:r['median'] for r in rows}
    return dict(scope='G42 inventory pass only; lifted contacts and opening data, no whole day',
                rows=rows, ratio=times[1_000_000]/times[100_000],
                **{k:data[k] for k in ('capacity','device','graph','journal_budget','kernel',
                                       'multiprocessors','script','seed','variant','width')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    result = summary(json.loads(raw))
    result['input_sha256'] = sha256(raw).hexdigest()
    doc = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open('x', encoding='utf-8') as file:
        file.write(doc+'\n')


if __name__ == '__main__':
    main()
