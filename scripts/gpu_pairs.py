"""Paired G60 comparisons from verified v1 receipts. Read only; never launches a job."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from scripts import gpu_exchange as g
from scripts import gpu_money_report as report
from scripts import gpu_relay as relay


SOURCE = '019fa9a65885749404ec669ac327e0900107a3fd0cad8cad219d3d977cb33d45'
CONTROL = 'laptop-10k-01'
SEEDS = tuple(range(2161, 2166))
LAPTOP = {(f'laptop-{k:03}k-m{seed}' if (k, seed) != (10, 2161) else CONTROL):
          (k*1000, seed) for seed in SEEDS for k in (10, 20)}
PAIRS = {
    'tower100_20': (('tower', 100000), ('tower', 20000)),
    'tower50_20': (('tower', 50000), ('tower', 20000)),
    'tower100_50': (('tower', 100000), ('tower', 50000)),
    'laptop20_10': (('laptop', 20000), ('laptop', 10000)),
    'crossover20': (('tower', 20000), ('laptop', 20000)),
    'crossover10': (('tower', 10000), ('laptop', 10000)),
}
MEASURES = (report.MEAN, report.MED, report.FIXED, report.GINI, 'living_standard_p10',
            'living_standard_p90', 'living_standard_top_decile_share', 'stock_value_gini',
            'aspiration_shortfall_share', 'top_specialty', 'mean_leader_share',
            'average_efficiency', 'retailer_share', 'per_capita_output', 'per_capita_trades',
            'tce', 'spoil')


def laptop_job(key):
    pop, seed = LAPTOP[key]
    if key == CONTROL:
        return g.new_job(key, pop, 'laptop')
    return g.new_job(key, pop, 'laptop', action='review-new-run', revision=relay.SIMULATOR,
                     money=True, seed=seed, target=3000)


def network_stats(doc, start, end):
    """Graph stock at the end of the block, trading and selection flows over it."""
    data, n = doc['data'], doc['population']
    clocks = data['clocks']
    offset = start-doc['start']
    count = end-start+1
    g.need(start >= 101 and offset >= 0 and count > 0 and end <= doc['through'],
           'Need a complete interval with a full address book')
    accepted = data['columns'].index('accepted_trade_count')
    out = dict(last_directed=None, last_hubs=None, last_max_incoming=None,
               last_no_incoming=None, last_effective_fraction=None)
    totals = [0]*7
    for i in range(offset, offset+count):
        row = clocks['choices'][i]
        direct, reciprocal, random, earned, positive, replaced, visitors = row
        g.need(direct == clocks['unilateral_trades'][i] and
               direct+reciprocal == data['rows'][i][accepted], 'Wrong trade counts by direction')
        g.need(random+earned == n and earned == replaced and positive <= n and
               earned <= visitors <= direct, 'Wrong directed contact choices')
        for j, value in enumerate(row):
            totals[j] += value
    direct, reciprocal, random, earned, positive, _, visitors = totals
    out.update(one_way=report.divide(direct, direct+reciprocal),
               from_visitors=earned/(n*count), random_contact=random/(n*count),
               positive_removed=positive/(n*count), visitors=visitors/(n*count))
    graphs = [v for v in data['networks'] if v['day'] == end]
    g.need(len(graphs) <= 1, 'Multiple graph snapshots for the same day')
    if graphs:
        v = graphs[0]
        arcs = n*100
        g.need(v['population'] == n and v['directed_arcs'] == arcs and
               2*v['mutual_pairs'] + v['one_way'] == arcs and
               1.-1.e-10 <= v['contact_hhi']*n <= n and
               100 <= v['max_incoming'] < n and 0 <= v['no_incoming'] < n and
               0 <= v['top_one_pct_share'] <= 1, 'Inconsistent contact coverage')
        out.update(last_directed=v['one_way']/arcs, last_hubs=v['top_one_pct_share'],
                   last_max_incoming=v['max_incoming'], last_no_incoming=v['no_incoming']/n,
                   last_effective_fraction=1./(v['contact_hhi']*n))
    return out


def money_stats(item):
    """Distinguish a share of the identified flow from its absolute coverage."""
    out = {k: item[k] for k in ('medium', 'net', 'private', 'distribution', 'broad', 'prior')}
    leaders = item['leaders'].get('medium')
    winners = item['winners']['medium']
    out.update(leader_share=leaders['top'][0][1] if leaders else None,
               hhi=leaders['hhi'] if leaders else None,
               turnover=report.divide(winners['changes'], winners['days_of_ten'] - 1)
               if winners['days_of_ten'] >= 2 else None)
    for group in ('g0', 'rare', 'new', 'small', 'last10'):
        for metric in ('pay', 'pay_value', 'medium', 'medium_net', 'distribution', 'issued',
                       'pay_both', 'consumed', 'coverage', 'same_three', 'other_three',
                       'same_centres', 'other_centres', 'combined_three', 'combined_centres',
                       'same_intensity', 'other_intensity', 'pay_edges'):
            out[f'{group}_{metric}'] = item['shares'][group][metric]
        relative = out[group+'_medium']
        # If issued > 0 and no medium was identified, the contribution is 0,
        # but the group's share within the missing medium remains undefined.
        out[group+'_contribution'] = (None if item['medium'] is None else
                                      (relative or 0.) * item['medium'])
    for group in ('g0', 'rare', 'new', 'rest'):
        for metric in ('outside_rate', 'different_rate', 'coverage', 'distribution_rate',
                       'net_rate', 'payment_floor', 'issued'):
            out[f'{group}_{metric}'] = item['shares'][group][metric]
    return out


def cycle_check(summary, windows=()):
    """Same dated peak, trough and recovery; never infer receipts from a score."""
    mature = summary['mature']
    dates = ('peak', 'bottom', 'rebound')
    days = {w['through']: w for w in mature['blocks']}
    events = [e for e in mature['cycles']['events'] if e['rebound'] is not None]
    points = [tuple(e[t] for t in dates) for e in events]
    payments = {tuple(e[t] for t in dates): e for e in summary.get('events', ())}
    g.need(len(payments) == len(summary.get('events', ())) and
           set(payments).issubset(points), 'Inconsistent event calendar')
    levels = {k: [[days[t][k] for t in p] for p in points]
              for k in ('index', 'gini', 'fixed', 'median', 'trades', 'friction')}
    for k in ('pay', 'pay_value', 'pair_good', 'medium', 'new', 'coverage'):
        levels[k] = [payments[p][k] if p in payments else [None]*3 for p in points]
    source = {w['through']: w for w in windows}
    g.need(len(source) == len(windows), 'Duplicate payment interval')

    def rate(t, key, group):
        w = source[t]
        g.need(w['start'] == t-9, 'Partial payment interval')
        return sum(w['products'][key][group]) * 1000 / (10*summary['n'])

    for k in ('pay', 'pay_edges', 'pay_both', 'pay_people'):
        for label, group in (('rare', slice(25)), ('rest', slice(25, None))):
            levels[label+'_'+k] = [[rate(t, k, group) for t in p]
                                   if p in payments and all(t in source for t in p)
                                   else [None]*3 for p in points]

    def changes(seq, j):
        return [None if row[j] is None or row[j+1] is None else row[j+1]-row[j]
                for row in seq]

    def stats(delta, index):
        known = [v for v in delta if v is not None]
        signs = [(x > 0) == (y > 0) for x, y in zip(delta, index, strict=True)
                 if x is not None and x != 0 and y != 0]
        return dict(n=len(known), up=sum(x > 0 for x in known), down=sum(x < 0 for x in known),
                    median=statistics.median(known) if known else None,
                    same=sum(signs), comparable=len(signs))

    result = dict(confirmed=len(points), matched=len(payments))
    for j, stage in enumerate(('decline', 'recovery')):
        index = changes(levels['index'], j)
        result[stage] = {k: stats(changes(series, j), index) for k, series in levels.items()}
    return result


def describe(doc, machine):
    g.need(doc['status'] == 'complete' and doc['start'] == 1 and
           doc['through'] == doc['target'] == 3000, 'Not one full experiment')
    g.need(doc['money'] and doc['runtime'] == SOURCE and doc['observer'] == g.OBSERVER,
           'Missing observer or different source')
    g.need(doc['sm'] == {'laptop': 89, 'tower': 120}[machine], 'Unexpected GPU architecture')
    g.need(len(doc['data']['windows']) == 300 and all(
        a == 10*j+1 and b == a+9 and (low is None) == (j == 0)
        for j, (a, b, low, _) in enumerate(doc['data']['windows'])), 'Discontinuous payment data')
    summary, windows = report.read_reply(doc)
    mean = summary['mature']['mean']
    stats = {k: mean[k] for k in MEASURES}
    cycles = summary['mature']['cycles']
    stats.update(network_stats(doc, 101, 3000))
    stats.update(confirmed=cycles['confirmed'],
                 median_fall=cycles['median_fall'],
                 seconds=summary['time']['mature_without_saves'],
                 all_seconds=summary['time']['all'])
    main = summary['money']
    stats.update(money_stats(main))
    phases = {}
    for end, half in summary['halves'].items():
        phases[end] = {k: half['mean'][k] for k in MEASURES}
        phases[end].update(money_stats(half['money']))
        phases[end].update(network_stats(doc, max(101, int(end)-499), int(end)))
    for k in ('medium', 'rare_contribution', 'new_contribution', report.MED, report.GINI):
        x, y = phases['500'][k], phases['3000'][k]
        stats['change_'+k] = None if x is None or y is None else y-x
    return dict(job=doc['job'], machine=machine, seed=doc['seed'],
                population=doc['population'], sm=doc['sm'], source=doc['runtime'],
                native=doc['native'], series=relay.digest(doc['data']), stats=stats, phases=phases,
                leaders=main['leaders'].get('medium', {}).get('top', []),
                checkpoints=len(doc['data']['checkpoints']), cycle_check=cycle_check(summary, windows),
                grids=cycles['grids'], totals=main['totals'], trade_count=summary['count'])


def contrast(runs, left, right, seeds):
    """Within a seed subtract right from left. A day is never a replicate."""
    split = {}
    for seed in seeds:
        a, b = [runs.get((*key, seed)) for key in (left, right)]
        if a is None or b is None:
            continue
        if left[0] == right[0]:
            g.need(a['native'] == b['native'], 'Different binaries on the same host')
        split[str(seed)] = {k: (x-b['stats'][k] if x is not None and b['stats'][k] is not None else None)
                            for k, x in a['stats'].items()}
    summaries = {}
    for k in next(iter(split.values()), {}):
        values = [s[k] for s in split.values() if s[k] is not None]
        if values:
            summaries[k] = dict(n=len(values), median=statistics.median(values),
                                minimum=min(values), maximum=max(values),
                                up=sum(x>0 for x in values), down=sum(x<0 for x in values))
    return dict(planned=len(seeds), matched=len(split), missing=[n for n in seeds if str(n) not in split],
                diff=split, summary=summaries)


def repetitions(records):
    """Keep distinct machines and populations separate, with one vote per seed."""
    panels = {}
    for machine, n, seed in sorted(records):
        key = f'{machine}_{n}'
        panels.setdefault(key, dict(machine=machine, population=n, seeds=[], summary={}))
        panels[key]['seeds'].append(seed)
    for panel in panels.values():
        group = [records[panel['machine'], panel['population'], seed] for seed in panel['seeds']]
        g.need(len({r['native'] for r in group}) == 1, 'Different binaries within repeats')
        for key in group[0]['stats']:
            values = [r['stats'][key] for r in group if r['stats'][key] is not None]
            if values:
                panel['summary'][key] = dict(n=len(values), median=statistics.median(values),
                                             minimum=min(values), maximum=max(values))
    return panels


def assemble(records):
    runs = {(r['machine'], r['population'], r['seed']): r for r in records}
    g.need(len(runs) == len(records), 'Repeated cell, select one experiment explicitly')
    g.need(len({r['series'] for r in records}) == len(records), 'Repeated data')
    pairs = {k: contrast(runs, *choice, (2161,) if k == 'crossover10' else SEEDS)
             for k, choice in PAIRS.items()}
    a = pairs['crossover20']['diff'].get('2161')
    b = pairs['crossover10']['diff'].get('2161')
    residual = None
    if a and b:
        residual = {k: a[k]-b[k] if a[k] is not None and b[k] is not None else None for k in a}
    return dict(schema=1, start=101, end=3000, planned=len(LAPTOP)+len(relay.PRESETS),
                finished=len(records), primary='tower100_20.medium',
                measurements=records, contrasts=pairs, interaction2161=residual,
                repetitions=repetitions(runs))


def join(replies):
    """Use a verified prefix, including paused parts; never fill a missing day."""
    relay.result_digest(replies)
    parts = g.chain(replies)
    if len(parts) == 1:
        return parts[0]
    data = dict(parts[0]['data'])
    for k in ('rows', 'networks', 'checkpoints', 'windows'):
        data[k] = [row for d in parts for row in d['data'][k]]
    data['clocks'] = {k: [row for d in parts for row in d['data']['clocks'][k]] for k in g.CLOCKS}
    return dict(parts[-1], data=data, start=1, predecessor=None)


def read_campaign(base):
    records, progress = [], {}
    existing = None
    for key in (*LAPTOP, relay.EXISTING, *relay.PRESETS):
        if not g.job_path(base, key).exists():
            progress[key] = dict(state='not-requested')
            continue
        if key in LAPTOP:
            job = g.read_job(base, key)
            g.need(g.encoded(job) == g.encoded(laptop_job(key)), 'Unexpected laptop experiment')
            replies = g.receive(base, key)
            state = 'reported' if replies else 'planned'
            reason = None
        else:
            job, log, replies = relay.thread(base, key)
            state = log[-1]['event'] if log else 'uninvited'
            reason = log[-1]['reason'] if log else None
        current = progress[key] = dict(state=state, reason=reason)
        if not replies:
            continue
        last = relay.latest_observation(replies)
        current.update(through=last['through'], money=last['money'], status=last['status'])
        if key not in LAPTOP and state not in ('sent', 'received'):
            continue
        if last['status'] != 'complete' or last['through'] != 3000:
            continue
        doc = join(replies)
        if key == relay.EXISTING:
            summary, windows = report.read_reply(doc)
            existing = dict(population=doc['population'], seed=doc['seed'], sm=doc['sm'],
                            source=doc['runtime'], native=doc['native'], money=doc['money'],
                            series=relay.digest(doc['data']), mean=summary['mature']['mean'],
                            cycles=summary['mature']['cycles']['confirmed'],
                            time=summary['time'], one_way=summary['one_way'],
                            cycle_check=cycle_check(summary, windows),
                            contacts=network_stats(doc, 101, 3000))
            if not doc['money']:
                current['exclude'] = 'macroeconomy only'
                continue
            if (doc['seed'] not in SEEDS or doc['runtime'] != SOURCE or doc['sm'] != 120 or
                    len(doc['data']['windows']) != 300 or
                    any(w[2] is None for w in doc['data']['windows'][1:])):
                current['exclude'] = 'outside cohort or reset observer'
                continue
        if key in LAPTOP:
            g.need((doc['population'], doc['seed']) == LAPTOP[key], 'Wrong control run')
        records.append(describe(doc, job['machine']))
        current['included'] = True
    result = assemble(records)
    result['jobs'] = progress
    result['existing_tower'] = existing
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--box', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--html', type=Path)
    args = parser.parse_args()
    base = args.box.resolve(strict=True)
    g.need(g.job_path(base, CONTROL).exists(), 'Not the GPU experiment mailbox')
    result = read_campaign(base)
    report.save(result, args.out)
    if args.html:
        render(result, args.html)
    print(json.dumps(dict(finished=result['finished'], planned=result['planned'],
                     states=dict(Counter(x['state'] for x in result['jobs'].values())),
                     matched={k: x['matched'] for k, x in result['contrasts'].items()})))


def render(result, output):
    template = Path(__file__).with_name('gpu_pairs.html').read_text(encoding='utf-8')
    g.need(template.count('/*DATA*/') == 1, 'Expected one data slot')
    raw = json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    body = template.replace('/*DATA*/', raw)
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        g.need(output.read_text(encoding='utf-8') == body, 'Do not overwrite a different report')
    else:
        with output.open('x', encoding='utf-8') as file:
            file.write(body)


if __name__ == '__main__':
    main()
