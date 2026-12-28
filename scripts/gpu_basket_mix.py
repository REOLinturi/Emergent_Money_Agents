"""Passive composition checks for short G60 group-width trials, not agent inputs."""
from __future__ import annotations

import numpy as np

from scripts.gpu_exchange import need, number, sha
from scripts.parallel_lab import money_flow as money

LEGS = ('direct_net', 'pay_net', 'pay_loss', 'active_net', 'change_net',
        'leg_loss', 'consumed', 'production', 'turnover')
COUNTS = ('direct', 'direct_edges', 'pay_edges', 'active', 'active_edges')
OUTCOMES = ('living_standard_median', 'living_standard_gini',
            'fixed_basket_living_standard_median', 'aspiration_shortfall_share')


def price_vector(quote):
    vector = np.ascontiguousarray(quote, dtype='<f8')
    need(vector.shape == (money.G,) and np.all(np.isfinite(vector)) and vector.min() >= 0
         and vector.max() > 0, 'Invalid opening weights')
    return vector


def daily(row, info, counts, fields, quote):
    """Rows in counts already belong to owners, not to calendar positions."""
    weights = price_vector(quote)
    n = info['population']
    need(counts.shape == (2, n, 3) and counts.dtype.kind in 'iu' and counts.min() >= 0,
         'Incomplete owner counts')
    direct = counts[0, :, 1]
    bought = int(np.count_nonzero(direct))
    metrics = {k: number(float(row[k])) for k in OUTCOMES}
    for key in COUNTS:
        count = number(float(fields[key].sum()))
        need(count.is_integer(), 'Fractional agreements')
        metrics[key] = int(count)
    need(info['consumption'] == metrics['direct'] == direct.sum()
         and info['inventory'] == metrics['active'] == counts[1, :, 1].sum()
         and metrics['direct'] + metrics['active'] == info['accepted']
         and bought <= metrics['direct_edges'] <= metrics['direct']
         and bought <= metrics['pay_edges'] <= metrics['direct']
         and metrics['active_edges'] <= metrics['active'], 'Incomplete buyer coverage')
    metrics.update(buyers=bought, one_purchase=int(np.count_nonzero(direct == 1)),
                   max_purchases=int(direct.max()), direct_stale=int(counts[0,:,2].sum()))
    for key in LEGS:
        metrics[key] = number(float(fields[key] @ weights))
    metrics['direct_units'] = number(float(fields['direct_net'].sum()))
    metrics['consumed_units'] = number(float(fields['consumed'].sum()))
    # Gross flows two ways. Payment loss is a subset of leg_loss, not extra.
    need(np.isclose(metrics['turnover'], sum(metrics[k] for k in
                    ('direct_net','pay_net','active_net','change_net','leg_loss')),
                    rtol=3e-10, atol=1e-6), 'Unbalanced two-way value')
    return metrics


def window(series, routes, quote):
    """Use one common opening time-cost vector, not raw quantities or private prices."""
    weights = price_vector(quote)
    money.check_fields(routes)
    out = {'opening': sha(weights)}
    by_good = {}
    for k in ('direct', 'direct_edges', 'direct_net', 'consumed'):
        values = np.asarray(series[k]).sum(axis=0)
        by_good[k] = values if k in COUNTS else values * weights
    by_good['direct_units'] = series['direct_net'].sum(axis=0)
    money.check_fields(by_good)
    need(np.all(by_good['direct_edges'] <= by_good['direct'])
         and not np.any((by_good['direct']==0) & (by_good['direct_units']>0)),
         'Broken product count')
    out['by_good'] = {k:v.tolist() for k,v in by_good.items()}
    for k in money.ROUTE:
        values = weights * routes[k]
        out[k] = number(float(values.sum()))
        out['rare_' + k] = number(float(values[money.LOW].sum()))
    need(np.allclose(routes['issued'],series['turnover'].sum(axis=0),rtol=3e-10,atol=1e-7),
         'Wrong window turnover')
    return out


def verify(result):
    days, out = result['days'], result['baskets']
    need(len(days) == money.WINDOW and
         all(r['mix']['direct'] + r['mix']['active'] == r['trades'] for r in days) and
         sum(r['trades'] for r in days) == result['settled'], 'Wrong trial population')
    need(np.isclose(sum(r['mix']['turnover'] for r in days), out['issued'],
                    rtol=3e-10, atol=1e-6), 'Mixed window valuations')
    for k, values in out['by_good'].items():
        need(np.isclose(sum(r['mix'][k] for r in days),sum(values),rtol=3e-10,atol=1e-6),
             'Product totals disagree: ' + k)
    for prefix in ('', 'rare_'):
        need(0 <= out[prefix+'medium_net'] <= out[prefix+'medium'] + 1e-6
             and out[prefix+'medium'] <= out[prefix+'issued'] * (1+3e-10) + 1e-6,
             'Invalid coverage bounds')


def decompose(a, b):
    """Split the change in mean value per purchase, not the change in welfare."""
    need(a['opening'] == b['opening'], 'Not common prices')
    def dist(book):
        x = book['by_good']
        counts = np.asarray(x['direct'], dtype=float)
        values = np.asarray(x['direct_net'], dtype=float)
        money.check_fields({'counts':counts, 'values':values})
        live = counts>0
        need(live.any() and not values[~live].any(), 'No purchases or missing count')
        return counts/counts.sum(), np.divide(values,counts,out=np.zeros_like(values),where=live)
    p, x = dist(a)
    q, y = dist(b)
    common = (p>0)&(q>0)
    base = float(p@x)
    need(base>0, 'No purchase value')
    # On a single-sided good no change in lot size can be observed.
    size = ((p+q)*(y-x)*0.5)[common].sum()
    mix = ((q-p)*(x+y)*0.5)[common].sum()
    support = (q*y-p*x)[~common].sum()
    change = q@y-base
    need(np.isclose(size+mix+support,change,rtol=1e-10,atol=1e-9*base), 'Split mismatch')
    return dict(common=int(common.sum()),smaller=int((common & (y<x)).sum()),
                larger=int((common & (y>x)).sum()),within=float(size/base),
                mix=float(mix/base),support=float(support/base),change=float(change/base))
