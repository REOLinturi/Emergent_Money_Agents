"""Indegree concentration and random-pair overlap, using aggregate receipts only.

Out-neighbours are directed. A pair of people can select a common peer without
any of them being reciprocal. These are counts of shared candidates, not
probabilities, trades, simultaneous writers or the actual calendar.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from scripts import gpu_exchange as g, gpu_pairs as pairs, gpu_relay as relay


def overlap(graph):
    n = g.integer(graph['population'], 103, 1_000_000)
    arcs = g.integer(graph['directed_arcs'], 100*n, 100*n)
    peak = g.integer(graph['max_incoming'], 100, n-1)
    none = g.integer(graph['no_incoming'], 0, n-1)
    one = g.integer(graph['one_way'], 0, arcs)
    g.need(one+2*g.integer(graph['mutual_pairs'], 0, arcs//2) == arcs, 'Directed count mismatch')
    top = g.number(graph['top_one_pct_share'], 0., 1.)
    hhi = g.number(graph['contact_hhi'], 0., 1.)
    # HHI is sum(d*d) / arcs**2. Restore the integer second moment;
    # every ordered pair of distinct visitors to a peer contributes one.
    raw = hhi*arcs**2
    moment = round(raw)
    same = moment-arcs
    g.need(abs(raw-moment) < 0.125 and same % 2 == 0 and
           (n-none)*moment >= arcs**2 and moment <= peak*arcs and
           peak <= round(top*arcs) <= max(1,n//100)*peak, 'Inconsistent incoming distribution')
    shared = same / (n*(n-1))
    independent = 100**2 * (n-2) / (n-1)**2
    return dict(day=graph['day'], same=same, peak=peak, no_incoming=none,
                top_one_pct=top, unilateral=one/arcs, shared=shared, uniform=independent,
                relative=shared/independent)


def scenario(row, measured, target, width):
    """Assume constant mean and variance of the number of incoming nominations."""
    if not 103 <= measured <= target <= 1_000_000 or not 1 <= width <= target:
        raise ValueError('Bad group or population')
    common = row['shared']*(measured-1)/(target-1)
    return dict(population=target, width=width, shared=common,
                other_references_per_slot=common*(width-1)/100)


def analyse(base, key):
    if key in pairs.LAPTOP:
        job = g.read_job(base, key)
        g.need(g.encoded(job) == g.encoded(pairs.laptop_job(key)), 'Unexpected request')
        docs = g.receive(base, key)
    else:
        _, log, docs = relay.thread(base, key)
        g.need(log and log[-1]['event'] in ('sent', 'received'), 'No handoff')
    doc = pairs.join(docs)
    n = doc['population']
    graphs = doc['data']['networks']
    rows = []
    for end in range(500, 3001, 500):
        hits = [x for x in graphs if x['day'] == end]
        g.need(len(hits) == 1, 'Expected one network at every 500th close')
        row = overlap(hits[0])
        view = pairs.network_stats(doc, max(101, end-499), end)
        check = (10000/view['last_effective_fraction']-100)/(n-1)
        g.need(math.isclose(check, row['shared'], rel_tol=1.e-12), 'Second moment mismatch')
        row['trades_unilateral'] = view['one_way']
        rows.append(row)
    data = {k: doc[k] for k in ('job', 'seed', 'population', 'sm', 'native', 'money', 'runtime')}
    data.update(receipt=relay.result_digest(docs), networks=rows, scenarios=[
        scenario(rows[-1], n, population, width)
        for population, width in ((n,512), (1_000_000,512), (1_000_000,2048), (1_000_000,4096))
    ])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('jobs', nargs='+')
    args = parser.parse_args()
    allowed = {*pairs.LAPTOP, relay.EXISTING, *relay.PRESETS}
    if not set(args.jobs) <= allowed or len(set(args.jobs)) != len(args.jobs):
        parser.error('Choose distinct registered experiments')
    results = [analyse(args.box, key) for key in args.jobs]
    print(g.publish_local(args.out, dict(schema=1, scope=__doc__, results=results)))


if __name__ == '__main__':
    main()
