"""Did payment flows grow, or did the denominator shrink? Offline G60 check.

Use the same historic entry times as gpu_money_within. The two slices end
30 and 10 days before the boundary. No future information reaches the model.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from scripts import gpu_exchange as g
from scripts import gpu_money_report as report
from scripts.gpu_money_audit import digest, matches


def decomposition(m0, m1, d0, d1):
    """Symmetric, exact difference of two ratios, including starts from zero."""
    if not ((d0 > 0).all() and (d1 > 0).all()):
        raise ValueError('Undefined route share')
    volume = (m1 - m0) * (1/d0 + 1/d1) / 2
    exposure = (m1 + m0) * (1/d1 - 1/d0) / 2
    change = m1/d1 - m0/d0
    np.testing.assert_allclose(volume + exposure, change, rtol=1e-10, atol=1e-11)
    return change, volume, exposure


def read_units(root):
    progress = g.load(root/'progress.json')
    doc = g.export(g.new_job('local-only', progress['plan']['population']), root)
    g.need(doc['money'] and doc['status'] == 'complete' and doc['start'] == 1
           and doc['through'] == 3000, 'Use one uninterrupted instrumented series')
    rows = (root/'money_windows.jsonl').read_bytes().splitlines()
    g.need(len(rows) == 300, 'Need 300 ten-day windows')
    keys = ('medium', 'issued', 'distribution', 'medium_net', 'opening_cost', 'pay_edges',
            'pay_people', 'pay_both', 'pay', 'consumed')
    fields = {k: [] for k in keys}
    membership = []
    previous = None
    for i, (line, data) in enumerate(zip(rows, doc['data']['windows'], strict=True)):
        start, end, low, vectors = data
        g.need(end == 10*(i+1) and start == end-9, 'Invalid dates')
        path = root/'money'/f'{end:07d}.npz'
        g.need(digest(path) == g.parse(line)['sha256'], 'Unverified source')
        with np.load(path, allow_pickle=False) as a:
            np.testing.assert_array_equal(a['cycle'], np.arange(start, end+1))
            if previous is not None:
                np.testing.assert_array_equal(a['lagged_consumption'], previous)
                np.testing.assert_array_equal(np.sort(np.argsort(previous, kind='stable')[:25]), low)
            previous = a['consumed'][-1]
            if start <= 100:
                continue
            membership.append(np.isin(np.arange(100), low))
            for key in fields:
                v = a[key]
                if key in ('pay_edges', 'pay_people', 'pay_both', 'pay', 'consumed'):
                    g.need(v.shape == (10, 100), 'Expected daily counts')
                    v = v.sum(axis=0)
                    weighted = v
                else:
                    weighted = v*a['opening_cost']
                g.need(v.shape == (100,) and np.isfinite(v).all() and (v >= 0).all(),
                       'Unexpected window data')
                if key != 'opening_cost':
                    matches(weighted, vectors[g.PRODUCTS.index(key)], key)
                fields[key].append(v)
    return doc, np.asarray(membership), {k: np.asarray(x) for k, x in fields.items()}


def describe(mask, fields, entering, consecutive=2, side=5):
    """Match changing products to their own stable windows in the initial state."""
    g.need(1 <= consecutive <= side and side >= 4, 'Bad persistence or lead')
    series = mask if entering else ~mask
    dates = np.arange(side, len(mask)-side)
    origin = np.logical_and.reduce([~series[dates-j] for j in range(1, consecutive+1)])
    changed = origin & np.logical_and.reduce([series[dates+j] for j in range(consecutive)])
    stable = origin & np.logical_and.reduce([~series[dates+j] for j in range(consecutive)])
    d = fields['issued']
    valid = (d[dates-4] > 0) & (d[dates-2] > 0)
    indexes, goods = np.nonzero(changed & valid)
    t = dates[indexes]
    counts = dict(candidates=int(changed.sum()), excluded=int((changed & ~valid).sum()),
                  n=len(t), goods=len(np.unique(goods)))
    if not len(t):
        return counts

    def before_after(key):
        x = fields[key]
        return x[t-4, goods], x[t-2, goods]

    def signs(diff):
        return dict(up=int((diff > 0).sum()), down=int((diff < 0).sum()),
                    flat=int((diff == 0).sum()))

    m0, m1 = before_after('medium')
    d0, d1 = before_after('issued')
    delta, volume, exposure = decomposition(m0, m1, d0, d1)
    grew = delta > 0
    counts.update(up_with_quantity=int((grew & (m1 > m0)).sum()),
                  up_without_quantity=int((grew & (m1 <= m0)).sum()),
                  down_with_quantity_loss=int(((delta < 0) & (m1 < m0)).sum()))
    directions = {key: signs(b-a) for key in fields for a, b in [before_after(key)]}
    directions['share'] = signs(delta)
    averages = dict(before=float(np.mean(m0/d0)), after=float(np.mean(m1/d1)),
                    delta=float(delta.mean()), volume=float(volume.mean()), exposure=float(exposure.mean()))
    comparisons = []
    for good in np.unique(goods):
        hits = goods == good
        others = dates[stable[:, good] & valid[:, good]]
        if not len(others):
            continue
        def rate(which):
            return fields['medium'][which, good] / d[which, good]
        base_change = rate(others-2) - rate(others-4)
        comparisons.append(dict(index=int(good), n=int(hits.sum()), reference=len(others),
                                event=float(delta[hits].mean()), stable=float(base_change.mean()),
                                volume=float(volume[hits].mean()), exposure=float(exposure[hits].mean())))
    per_good = [c['event']-c['stable'] for c in comparisons]
    counts.update(directions=directions, changes=averages, same_good=comparisons,
                  matched_goods=len(comparisons),
                  matched_up=sum(v > 0 for v in per_good),
                  matched_mean=float(np.mean(per_good)) if per_good else None)
    return counts


def analyze(root):
    doc, mask, full = read_units(root)
    n = mask.sum(0)
    keep = (np.arange(100) >= 25) & (n >= 15) & (n <= len(mask)-15)
    idx = np.flatnonzero(keep)
    fields = {k: x[:, keep] for k, x in full.items()}
    out = dict(seed=doc['seed'], population=doc['population'], series=g.sha(g.encoded(doc['data'])),
               days=[101, 3000], eligible=idx.tolist(),
               note='Descriptive only. Compare t-2 with t-4, not the boundary day in t-1.')
    for key, entering in [('entry', True), ('exit', False)]:
        results = {}
        for length in (1, 2, 3):
            result = describe(mask[:, keep], fields, entering, length)
            for record in result.get('same_good', []):
                record['good'] = int(idx[record.pop('index')])
            results[str(length)] = result
        out[key] = results
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run)
    report.save(result, args.out)
    print(json.dumps({k: {name: v for name, v in result[k]['2'].items()
                          if name not in ('directions', 'same_good')} for k in ('entry', 'exit')}))
