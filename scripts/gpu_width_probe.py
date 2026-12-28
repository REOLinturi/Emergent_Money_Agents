"""Short paired GPU calendar experiment on read-only G60 checkpoints.

Each treatment restarts the same day. Not a continuation, a tower job, or
an economic result. Trial timings exclude restores and full checkpoints.
"""
from __future__ import annotations

import argparse
from copy import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.parallel_lab import budget, day, money_flow, resident, tower
from scripts.parallel_lab.resident_trial import clear


def resize(dev, width):
    """Replace only the disposable per-owner scratch, not the sealed state."""
    if not 2 <= width <= 4096 or dev.trace_limit or dev.recognise or not dev.both or not dev.fast_schedule:
        raise ValueError('Only plain G60 Both widths 2..4096')
    if width == dev.width:
        return
    for name in ('idle', 'pay', 'image', 'local', 'evidence', 'info', 'trace', 'tickets'):
        buf = getattr(dev, name)
        if buf.shape[0] != dev.width:
            raise ValueError('Unexpected scratch layout')
        setattr(dev, name, dev.cp.empty((width, *buf.shape[1:]), buf.dtype))
    dev.width = width


def order(widths, repeats):
    if (repeats < 1 or len(widths) < 2 or len(set(widths)) != len(widths) or
            min(widths) < 2 or max(widths) > 4096):
        raise ValueError('Choose distinct laboratory widths and positive repeats')
    for i in range(repeats):
        shift = (i // 2) % len(widths)
        rotated = widths[shift:] + widths[:shift]
        for width in reversed(rotated) if i % 2 else rotated:
            yield i, width


class Timeline:
    """Place markers in the existing stream without waiting inside a group."""

    def __init__(self, dev):
        self.dev = dev
        self.original = dev.fun
        self.pending = None
        self.groups = [[], []]
        dev.fun = copy(self.original)
        dev.fun.packet = self.packet
        dev.fun.inventory = self.inventory

    def close(self):
        self.dev.fun = self.original

    def packet(self, grid, threads, args):
        if self.pending is not None or not 1 <= grid[0] <= self.dev.width:
            raise ValueError('Missing trade call')
        markers = [self.dev.cp.cuda.Event() for _ in range(3)]
        self.pending = (markers, grid[0])
        markers[0].record(self.dev.stream)
        self.original.packet(grid, threads, args)
        markers[1].record(self.dev.stream)

    def inventory(self, grid, threads, args):
        markers, count = self.pending
        stage = int(args[25])
        if grid[0] != count or stage not in (0, 1) or args[4].size != count:
            raise ValueError('Wrong paired stage')
        self.original.inventory(grid, threads, args)
        markers[2].record(self.dev.stream)
        self.groups[stage].append((count, markers))
        self.pending = None

    def finish(self, info):
        if self.pending is not None:
            raise ValueError('Incomplete paired stage')
        output = {}
        for label, series in zip(('need', 'stock'), self.groups, strict=True):
            if (len(series) != info['layout']['groups'] or
                    sum(size for size, _ in series) != info['population']):
                raise ValueError('Not all owners measured exactly once')
            for i, part in enumerate(('packet', 'search')):
                output[label + '_' + part] = sum(
                    self.dev.cp.cuda.get_elapsed_time(m[i], m[i+1]) for _, m in series
                ) / 1000
        output['other_device'] = info['device'] - sum(output.values())
        if min(output.values()) < 0:
            raise ValueError('Inconsistent event clock')
        self.groups = [[], []]
        return output


def sample(cp, kernels, codec, path, width, days, money, copies, panel, profile=False, *, trial=None):
    clear(cp)
    if copies == 1:
        e, dev = codec.restore(path, kernels)
    else:
        from scripts import gpu_lift_fixture
        e, dev, info = gpu_lift_fixture.prepare(cp, kernels, codec, path, copies)
        if panel.setdefault('fixture', info) != info:
            raise ValueError('Different opening state')
    resize(dev, width)
    if trial is not None:
        trial.bind(dev)
    book = money_flow.MoneyBook(dev) if money else None
    timer = Timeline(dev) if profile else None
    clocks = []
    cp.cuda.get_current_stream().synchronize()
    try:
        for i in range(days):
            t = perf_counter()
            if book:
                book.begin(e)
            snap, info = dev.step(e, full=False)
            row = dev.readout.record(e, snap)
            if book:
                book.end(e, row, info)
                if i + 1 == days or len(book.days) == money_flow.WINDOW:
                    book.close_window()
            cp.cuda.get_current_stream().synchronize()
            elapsed = perf_counter() - t
            if (info['layout']['mean_friends'] != 100 or not np.isfinite(e.state.stock).all()
                    or e.state.stock.min() < 0 or info['accepted'] != info['consumption'] + info['inventory']):
                raise ValueError('Invalid day')
            clocks.append(dict(wall=elapsed, cycle=e.cycle, groups=info['layout']['groups'],
                               schedule=hashlib.sha256(dev.ordered).hexdigest(),
                               living_standard_mean=row['living_standard_mean'],
                               living_standard_gini=row['living_standard_gini'],
                               **{k: info[k] for k in ('accepted', 'stale', 'peak', 'proposed', 'device',
                                                       'setup', 'market', 'export', 'consumption', 'inventory')}))
            if timer:
                clocks[-1]['events'] = timer.finish(info)
        return clocks
    finally:
        if timer:
            timer.close()
        if book:
            book.detach()
        if trial is not None:
            trial.close()


def preflight(meta, free, width, money, copies=1):
    cfg = meta['config']
    n = cfg['population'] * copies
    if (copies < 1 or not 100 < n <= 100_000 or meta['cycle'] < 100 or meta['width'] != 512 or
            cfg['active_acquaintances'] != 100 or cfg['acquaintances'] != 100):
        raise ValueError('Use mature G60/512, all 100 contacts required')
    cost = budget.projected(n, meta['pages'], width=max(512, width))['total']
    if money:
        cost += money_flow.extra_bytes(n, width)
    if free < cost * 1.1 + 1_000_000_000:
        raise MemoryError('Insufficient free GPU memory with safety margin')
    return cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--widths', nargs='+', type=int, default=[512, 1024])
    parser.add_argument('--days', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--money', action='store_true')
    parser.add_argument('--profile', action='store_true', help='CUDA markers for the two basket phases')
    parser.add_argument('--copies', type=int, default=1, help='>1: connected lift, not a population result')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plan = list(order(args.widths, args.repeats))
    if args.out.exists() or not 1 <= args.days <= 10 or len(plan) * len(args.checkpoints) * args.days > 200:
        parser.error('Choose an unused path and a short comparison of <= 200 measured days')
    if os.name == 'nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    priority = tower.priority()
    with tower.worker_lock(tower.ROOT / 'tmp' / 'tower.lock'), tower.AwakeGuard():
        import cupy as cp

        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        kernels = day.Kernels(cp, 8, True, True)
        codec = resident.Archive(cp)
        data = dict(scope=__doc__, script=tower.digest(Path(__file__)), schema=1,
                    kernel=kernels.sha256, priority=priority, money=args.money,
                    gpu=props['name'].decode(), sm=int(props['multiProcessorCount']),
                    days=args.days, repeats=args.repeats, panels=[], completed=False, profile=args.profile)
        if args.money:
            data['observer'] = tower.digest(money_flow.SOURCE)
        for folder in args.checkpoints:
            clear(cp)
            meta = json.loads((folder / 'manifest.json').read_bytes())
            free = cp.cuda.runtime.memGetInfo()[0]
            reserved = preflight(meta, free, max(args.widths), args.money, args.copies)
            panel = dict(through=meta['cycle'], population=meta['config']['population'] * args.copies,
                         copies=args.copies,
                         seed=meta['config']['seed'], checkpoint=meta['sha256'],
                         budget=reserved, free=int(free), runs=[])
            data['panels'].append(panel)
            # Compile both readouts before timing. Discard this day.
            if len(data['panels']) == 1:
                sample(cp, kernels, codec, folder, args.widths[0], 1, args.money, args.copies, panel, args.profile)
            for block, width in plan:
                rows = sample(cp, kernels, codec, folder, width, args.days, args.money, args.copies, panel,
                              args.profile)
                for old in panel['runs']:
                    if old['width'] == width and rows[0]['schedule'] != old['clocks'][0]['schedule']:
                        raise AssertionError('The same width did not restore the same first schedule')
                panel['runs'].append(dict(block=block, width=width, clocks=rows))
                tower.save(args.out, data)
                print(meta['cycle'], block, width, round(np.mean([x['wall'] for x in rows]), 4),
                      [r['groups'] for r in rows], flush=True)
        data['completed'] = True
        tower.save(args.out, data)


if __name__ == '__main__':
    main()
