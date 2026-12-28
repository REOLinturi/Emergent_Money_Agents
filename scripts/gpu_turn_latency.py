"""Compare G60 day latency and longest buyer turns within existing runs, not live trials."""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
from statistics import median

from scripts import gpu_exchange as g, gpu_turn_risk as risk


FIRST = 101
LIMITS = (1500, 3000, 5000)
WINDOWS = ((20, .02), (40, .03), (60, .05))


@dataclass(frozen=True)
class Day:
    cycle: int
    peak: int
    sales: int
    proposals: int
    stale: int
    direct: int
    device: float
    wall: float

    @classmethod
    def from_record(cls, item, population):
        cycle = g.integer(item['cycle'], FIRST, 3000)
        g.need(item['population'] == population and item['layout']['mean_friends'] == 100,
               'Wrong population or incomplete contacts')
        peak = g.integer(item['peak'], 1, risk.CAP)
        proposals = g.integer(item['proposed'], 1)
        sales = g.integer(item['accepted'], 1, proposals)
        direct = g.integer(item['consumption'], 0, sales)
        stale = g.integer(item['stale'])
        # The peak includes stale attempts. There are two turns per owner.
        g.need(peak <= proposals+stale <= 2*population*peak and
               direct+g.integer(item['inventory']) == sales, 'Inconsistent day counters')
        device = g.number(item['device'])
        g.need(device > 0, 'Invalid device duration')
        return cls(cycle, peak, sales, proposals, stale, direct, device,
                   g.number(item['wall'], device))


def read_run(root):
    path = root/'days.jsonl'
    g.need(path.is_file() and not path.is_symlink() and path.stat().st_size <= 64_000_000,
           'Invalid daily journal')
    raw = path.read_bytes()
    meta = risk.inspect(root)
    g.need(path.read_bytes() == raw, 'Timing journal changed while checking the paired receipts')
    lines = raw.splitlines()
    g.need(len(lines) == meta['through'] >= FIRST, 'Missing days at full contacts')
    days = [Day.from_record(g.parse(line), meta['population']) for line in lines[FIRST-1:]]
    g.need(all(d.cycle == i for i, d in enumerate(days, FIRST)), 'Nonconsecutive days')
    source = {k: meta[k] for k in ('sm', 'population', 'seed', 'through', 'status')}
    return dict(**source, journal_sha256=g.sha(raw)), days


def controls(days, index, horizon, tolerance):
    """Match within one contiguous run. Neither duration nor elapsed wall time selects days."""
    x = days[index]
    candidates = []
    for y in days[max(0, index-horizon):index+horizon+1]:
        if y.peak >= LIMITS[0] or y.cycle == x.cycle:
            continue
        sold, quoted = y.sales/x.sales, y.proposals/x.proposals
        stock_mix = abs(y.direct/y.sales - x.direct/x.sales)
        stale_mix = abs(y.stale/y.proposals - x.stale/x.proposals)
        if max(abs(sold-1), abs(quoted-1)) > tolerance or max(stock_mix, stale_mix) > tolerance/4:
            continue
        distance = (abs(math.log(sold)) + abs(math.log(quoted)) + stock_mix + stale_mix
                    + .01*abs(y.cycle-x.cycle)/horizon)
        candidates.append((distance, y))
    candidates.sort(key=lambda pair: pair[0])
    return [day for _, day in candidates[:5]]


def share(days, selected):
    def ratio(field):
        return math.fsum(getattr(d, field) for d in selected)/math.fsum(getattr(d, field) for d in days)
    return dict(count=len(selected), day_share=len(selected)/len(days),
                device_share=ratio('device'), wall_share=ratio('wall'))


def compare(runs, horizon, tolerance):
    grouped = {str(lo): dict(n=0, matched=0, above=0) for lo in LIMITS}
    changes = {lo: [] for lo in LIMITS}
    seconds = []
    for _, days in runs:
        for index, d in enumerate(days):
            if d.peak < LIMITS[0]:
                continue
            lo = max(k for k in LIMITS if d.peak >= k)
            band = grouped[str(lo)]
            band['n'] += 1
            near = controls(days, index, horizon, tolerance)
            if len(near) < 3:
                continue
            base = median(t.device for t in near)
            band['matched'] += 1
            band['above'] += int(d.device > base)
            changes[lo].append(d.device/base - 1)
            seconds.append(d.device-base)
    for lo, series in changes.items():
        grouped[str(lo)]['median_relative_change'] = median(series) if series else None
    device = math.fsum(d.device for _, days in runs for d in days)
    return dict(window=horizon, count_tolerance=tolerance, mix_tolerance=tolerance/4,
                bands=grouped, signed_seconds=math.fsum(seconds),
                signed_share=math.fsum(seconds)/device)


def summarize(runs):
    days = [d for _, row in runs for d in row]
    g.need(days and all(row for _, row in runs), 'No full-contact observations')
    return dict(days=len(days), median_peak=median(d.peak for d in days),
                max_peak=max(d.peak for d in days), device=math.fsum(d.device for d in days),
                wall=math.fsum(d.wall for d in days),
                cumulative={str(k): share(days, [d for d in days if d.peak >= k]) for k in LIMITS},
                matching=[compare(runs, h, tol) for h, tol in WINDOWS])


def report(runs):
    g.need(runs and len({meta['sm'] for meta, _ in runs}) == 1, 'Use one GPU class')
    g.need(len({(m['population'], m['seed']) for m, _ in runs}) == len(runs), 'Repeated cell')
    ordered = sorted(runs, key=lambda row: (row[0]['population'], row[0]['seed']))
    populations = {}
    for n in sorted({m['population'] for m, _ in ordered}):
        rows = [r for r in ordered if r[0]['population'] == n]
        full = [r for r in rows if r[0]['status'] == 'complete']
        stat = dict(all_completed_days=summarize(rows))
        if full and len(full) < len(rows):
            stat['complete_runs_only'] = summarize(full)
        populations[str(n)] = stat
    return dict(schema=1, diagnostic_only=True, first_day=FIRST, turn_limit=risk.CAP,
                sources=[m for m, _ in ordered], populations=populations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    roots = [r.resolve(strict=True) for r in args.run]
    g.need(not any(args.out.resolve().is_relative_to(root) for root in roots),
           'Write the diagnostic outside the source experiments')
    if os.name == 'nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise RuntimeError('Cannot lower priority')
    from scripts.parallel_lab import tower
    with tower.AwakeGuard():
        data = report([read_run(root) for root in roots])
        g.publish_local(args.out, data)
    for n, result in data['populations'].items():
        totals = result['all_completed_days']
        print(n, totals['days'], totals['cumulative']['1500'], totals['matching'][1])


if __name__ == '__main__':
    main()
