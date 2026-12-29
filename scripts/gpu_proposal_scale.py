"""Offline bounds, not a simulator, reservation or GPU preflight.

The paired tower series anchors the cost. The four isolated trading-day
experiments supply *conditional* ratios only. Retain the full original
limits on people, launches, buffers and numerical checks.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import statistics

from scripts import gpu_exchange as g, gpu_proposal_pair as pair


BASE = Path(__file__).resolve().parents[1]/'experiment_results'
SHAPES = {'quiet2164': (2164, 2000), 'middle1500': (2161, 1500),
          'final3000': (2161, 3000), 'busy2165': (2165, 500)}
DAYS = 3000
OFFERS = 100*100
CHECKS = 2*OFFERS
CHUNK = 1 << 22
WIDTH = 4096


def counters(n, width=WIDTH, chunk=CHUNK):
    """Distinguish trace capacity from emitted receipt capacity (per stage)."""
    g.integer(n, 103, 1_000_000)
    g.integer(width, 1, WIDTH)
    g.integer(chunk, 1, CHUNK)
    # A true rejection consumes a proposal; a stale observation issues no receipt.
    raw = 2*n*CHECKS
    accepted = 2*n*OFFERS
    # Compute bit widths for counters after the final increment, not last index.
    return dict(population=n, max_raw_checks=raw, raw_counter_bits=raw.bit_length(),
                max_accepted=accepted, accepted_counter_bits=accepted.bit_length(),
                fits_raw_uint32=raw < 2**32, max_agents_raw_uint32=(2**32-1)//(2*CHECKS),
                width=width, chunk=chunk,
                raw_capacity=chunk+width*CHECKS, raw_fits_26=chunk+width*CHECKS < 2**26,
                paid_capacity=chunk+width*OFFERS, paid_fits_26=chunk+width*OFFERS < 2**26,
                same_slots_if_only_paid=width*OFFERS,
                full_trace_bytes=width*CHECKS*(13*8+4))


def traffic(counts, n):
    """Use aligned ten-day windows; compare rolling windows as a stress, not as history."""
    g.integer(n, 103, 100000)
    g.need(len(counts) == DAYS and all(type(x) is int and 0 <= x <= 2*n*OFFERS for x in counts),
           'Need complete accepted trade totals')
    prefix = [0]
    for x in counts:
        prefix.append(prefix[-1]+x)

    def peak(step):
        start = max(range(0, DAYS-9, step), key=lambda i: prefix[i+10]-prefix[i])
        total = prefix[start+10]-prefix[start]
        return dict(start=start+1, through=start+10, per_agent=total/n, observed=total,
                    proportional_bytes_at_1m_24=total*24*1_000_000/n,
                    proportional_bytes_at_1m_32=total*32*1_000_000/n,
                    within_study_ceiling=total<=1600*n)

    return dict(windows=DAYS//10, aligned=peak(10), rolling=peak(1),
                per_agent_ten_days=prefix[-1]/(n*(DAYS//10)))


def phase_ratios(key, doc):
    g.need(key in SHAPES and (doc['simulation_seed'], doc['day']) == SHAPES[key] and
           doc['standard'] == g.KERNEL and doc['gpu'] == 'NVIDIA GeForce RTX 4090 Laptop GPU',
           'Wrong phase experiment')
    times = {}
    for row in doc['rows']:
        ident = (row['n'], row['width'])
        values = [g.number(p['seconds']) for p in row['repeats']]
        g.need(ident not in times and len(values)==3 and min(values)>0 and
               statistics.median(values)==row['seconds'], 'Unexpected phase timing')
        times[ident] = row['seconds']
    base, full = 100000, 1000000
    return dict(seed=doc['simulation_seed'], day=doc['day'], source=g.sha(g.encoded(doc)),
                fixed_512=times[full,512]/times[base,512],
                fixed_4096=times[full,4096]/times[base,4096],
                wider=times[full,4096]/times[base,512],
                gain_100k=times[base,512]/times[base,4096],
                gain_1m=times[full,512]/times[full,4096])


def scenario(seconds, ratios, fraction):
    """Scale non-trading work linearly. Wider also changes scheduling."""
    g.need(g.number(seconds)>0 and 0<=g.number(fraction)<=1 and len(ratios)>0,
           'Invalid timing scenario')
    out = dict(trading_share=fraction)
    for policy in ('fixed_512', 'wider'):
        hours = [seconds*(fraction*r[policy]+(1-fraction)*10)/3600 for r in ratios]
        out[policy] = [min(hours), max(hours)]
    return out


def evaluate(base):
    data = pair.read_pair(base)
    g.need(data['comparison'] is not None and
           all(v['state']=='received' for v in data['jobs'].values()), 'Need two verified deliveries')
    trials = {}
    for key, result in data['reports'].items():
        doc, = g.chain(g.receive(base,key))
        g.need(g.sha(g.encoded(doc['data']))==result['series'], 'Input changed during calculation')
        col = doc['data']['columns'].index('accepted_trade_count')
        counts = [int(r[col]) for r in doc['data']['rows']]
        n = result['population']
        trials[str(n)] = dict(series=result['series'], clock=result['time'],
                              arrivals=traffic(counts,n), cutoff=result['budget'])
    ratios = [phase_ratios(k,g.load(BASE/('gpu_scale_turn_'+k+'.json'))) for k in SHAPES]
    seconds = trials['100000']['clock']['seconds']
    return dict(schema=1, scope='Offline planning bounds only. Neither a measurement of one million '
                'agents nor authority to change the observer or to launch an experiment.',
                tower=trials, time_factor=data['comparison']['seconds_ratio'],
                throughput_factor=data['comparison']['throughput_ratio'],
                linear_hours=10*seconds/3600, old_phase_ratios=ratios,
                sensitivities=[scenario(seconds,ratios,f) for f in (.5,.701,.85)],
                capacity=[counters(n) for n in (100000, 1000000)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    opt = parser.parse_args()
    base = opt.box.resolve(strict=True)
    g.need(not opt.out.exists() and not opt.out.resolve().is_relative_to(base),
           'Use a new report path outside the exchange')
    result = evaluate(base)
    g.publish_local(opt.out, result)
    print(result['linear_hours'], result['sensitivities'][1])


if __name__ == '__main__':
    main()
