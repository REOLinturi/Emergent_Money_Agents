"""Local, retrospective valuation of repeated barter with the same partner.

The alternative is a diagnostic: neither a new order nor the predicted path
of the simulation. No prices or information are sent to the agents.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.gpu_bridge_replay import EPS, bridges, offer, quote, replay


def chains(rows):
    """Maximal identical, uninterrupted two-leg repetitions. No reused fills."""
    runs = []
    for i, j, _ in bridges(rows):
        if j != i+1:
            continue
        key = tuple(map(int, (rows[i, 2], rows[i, 5], rows[i, 3], rows[j, 3])))
        if runs and runs[-1][1] == i and runs[-1][2] == key:
            runs[-1][1] = int(j)+1
        else:
            runs.append([int(i), int(j)+1, key])
    selected = [(i, stop) for i, stop, _ in runs if stop-i >= 6]
    if any(curr < end for (_, end), (curr, _) in zip(selected, selected[1:])):
        raise ValueError('Overlapping bundles')
    return selected


def worth(p, k, units):
    """Value a balance change at the individual's bid for gains, ask for losses."""
    return float(p[1 if units >= 0 else 2, k])*units


def bundle(rows, own, peer, held, seen, bank, cfg):
    """The first recorded X target applies before Z -> Y too: X is untouched."""
    a, b = rows[::2], rows[1::2]
    z, y, x = int(a[0, 5]), int(a[0, 3]), int(b[0, 3])
    if (len(a) != len(b) or len({x, y, z}) != 3 or np.any(rows[:, 6] != 0)
            or np.any(rows[:, 2] != rows[0, 2]) or np.any(rows[:, 4] != rows[0, 4])
            or np.any(a[:, 3] != y) or np.any(b[:, 5] != y)
            or np.any(a[:, 5] != z) or np.any(b[:, 3] != x)):
        raise ValueError('Not a clean chain')
    p, v = own.astype(float), peer.astype(float)
    tx, tz = v[5, x], v[6, z]
    if (min(tx, tz, v[5, y], v[6, y], v[1, z]*tx, p[2, z],
            v[2, x], p[1, x]*tz, p[1, z], v[2, z]) <= EPS):
        raise ValueError('Cannot analyze a clipped conversion')
    q = float(b[:, 9].sum())
    z_received = float((a[:, 9]*a[:, 10]).sum())
    y_received = float(a[:, 9].sum())
    y_back = float((b[:, 9]*b[:, 10]).sum())
    # Net Y positions, not an assertion that the very same lot returned.
    dy_a = y_received-y_back/v[6, y]
    dy_b = y_back-y_received/v[5, y]
    result = dict(repeats=len(a), goods=[z, y, x], x=q, y_loss=float(-dy_a-dy_b),
                  owner_net=float(worth(p, x, q)+worth(p, z, -z_received/tz)+worth(p, y, dy_a)),
                  peer_net=float(worth(v, x, -q/tx)+worth(v, z, z_received)+worth(v, y, dy_b)))
    floor = v[2, x]/(v[1, z]*tx)
    ceiling = p[1, x]*tz/p[2, z]
    mid = (floor+ceiling)/2
    goal = b[0, 8]
    score = quote(own, peer, x, z)
    result['positive_quote'] = bool(score > 0 and ceiling > floor and mid > EPS)
    if not result['positive_quote']:
        return result

    # Compare like-sized lots, not the entire larger offer against one small leg.
    # A hypothetical smaller, negotiated lot is NOT the kernel's chosen quantity.
    lot = np.float32(q)
    # Compare in f64. With a NumPy f32 scalar, q can round down in the comparison.
    if float(lot) < q:
        lot = np.nextafter(lot, np.float32(np.inf))
    lot = float(lot)
    if not q <= lot < np.inf:
        raise ValueError('Unrepresentable direct lot')
    result['rounding_x'] = lot-q

    def available(rate):
        values = [offer(own, peer, held, wallet, x, z, goal, cfg, unit_rate=rate)
                  for wallet in (seen, bank)]
        return min(amount if code == 0 else 0. for code, amount in values)

    def gain(rate):
        # Conservative comparison: revalue the difference, not two gross baskets.
        dz = lot*rate-z_received
        da = worth(p, x, lot-q)+worth(p, z, -dz/tz)+worth(p, y, -dy_a)
        db = worth(v, x, (q-lot)/tx)+worth(v, z, dz)+worth(v, y, -dy_b)
        return [float(da), float(db)]

    capacity = available(mid)
    result.update(mid_max_x=float(capacity), mid_fits=bool(capacity >= lot),
                  mid_delta=gain(mid) if capacity >= lot else None)

    # Include the bid/ask spread on the *difference* in final balances.
    # An interior witness suffices; failing this test does not prove impossibility.
    saving_a = worth(p, y, -dy_a)+worth(p, x, lot-q)
    saving_b = worth(v, y, -dy_b)+worth(v, x, (q-lot)/tx)
    max_extra = tz*saving_a/p[2 if saving_a >= 0 else 1, z]
    min_extra = -saving_b/v[2 if saving_b >= 0 else 1, z]
    cap = v[4 if v[3, z] == 11 else 0, z]
    room = min((held[z]-p[0, z])*tz, cap-max(seen[z], bank[z]))
    low = max(EPS, floor, (z_received+min_extra)/lot)
    high = min(ceiling, (z_received+max_extra)/lot, room/(lot+cfg[6]))
    result['trial'] = None
    if low < high:
        trial = (low+high)/2
        changes = gain(trial)
        if floor < trial < ceiling and available(trial) >= lot and min(changes) > 0:
            result['trial'] = dict(relative_price=float(trial/mid), delta=changes)
    return result


def inspect(data):
    rows = data['rows']
    starts = dict(chains(rows))
    checked = []
    skipped = 0

    def visit(i, own, peer, held, seen, bank):
        nonlocal skipped
        if i not in starts:
            return
        stop = starts[i]
        t, e = data['own_order'], data['external_order']
        between = (e > t[i]) & (e < t[stop-1])
        if np.any(data['external'][between, 2] == rows[i, 2]):
            skipped += 1
            return
        checked.append(bundle(rows[i:stop], own, peer, held, seen, bank, data['cfg']))

    observed = replay(**data, on_bridge=visit)
    if len(checked)+skipped != len(starts):
        raise ValueError('Missing bundle in replay')
    return dict(hit_limit=observed['hit_limit'], interrupted=skipped, bundles=checked)


def run(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    for key in ('actor', 'stage'):
        data[key] = int(data[key].item())
    return inspect(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args()
    if args.out.exists() or len({p.resolve() for p in args.files}) != len(args.files):
        parser.error('Use unique inputs and a new local output')
    results = [run(p) for p in args.files]
    rows = [r for result in results for r in result['bundles']]
    totals = dict(turns=len(results), bundles=len(rows), fills=2*sum(r['repeats'] for r in rows),
                  interrupted=sum(result['interrupted'] for result in results),
                  fit=sum(bool(r.get('mid_fits')) for r in rows),
                  both=sum(min(r['mid_delta']) > 0 for r in rows if r.get('mid_fits')),
                  trial=sum(bool(r.get('trial')) for r in rows))
    report = dict(schema=2, scope='Retrospective fixed X inventory lots; not actions or savings.',
                  turns=results, totals=totals)
    raw = json.dumps(report, allow_nan=False, indent=2)
    with args.out.open('x', encoding='utf-8') as file:
        file.write(raw+'\n')
    print(json.dumps(totals))
