"""Time the host side of day.Day.schedule on fixed, directed stress fixtures.

No day execution, trading, changes to contact lists, or economic observations.
The calendar varies daily; the graph is held fixed to isolate scheduling.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import gpu_group_headroom as head
from scripts.parallel_lab import population, tower


def timed(links, native, key, width):
    n = len(links)
    start = perf_counter()
    rng = np.random.default_rng(key)
    perm = rng.permutation(n).astype(np.int32)
    shuffle = perf_counter()
    colours, degree = native.lab_directed_groups(links, perm)
    grouped = perf_counter()
    groups, stats = population._groups(rng, perm, colours, width, degree)
    ordered = np.concatenate(groups)
    widths = np.asarray([len(group) for group in groups], np.int32)
    end = perf_counter()
    return ordered, widths, stats, dict(shuffle=shuffle-start, colour=grouped-shuffle,
                                       order=end-grouped, total=end-start)


def check(links, key, width, run):
    ordered, sizes, stats, durations = run
    groups, reference = population.fast_batches(links, key, width)
    if (not np.array_equal(ordered, np.concatenate(groups)) or
            not np.array_equal(sizes, [len(a) for a in groups]) or
            stats['groups'] != reference['groups'] or stats['mean_friends'] != 100):
        raise AssertionError('Changed schedule')
    if min(durations.values()) < 0:
        raise AssertionError('Invalid timer')
    return dict(seed=key, width=width, groups=int(len(sizes)), colours=int(stats['colours']),
                order_hash=hashlib.sha256(ordered).hexdigest(),
                widths_hash=hashlib.sha256(sizes).hexdigest(), **durations)


def panel(base, seed, cycle, copies, widths, repeats, native):
    first = seed + cycle * 1_000_003
    if copies == 1:
        links = base
    else:
        links, back = population.lift(base, copies, first)
        del back
    digest = hashlib.sha256(links).hexdigest()
    population.fast_batches(links, first, widths[0])
    rows = []
    for rep in range(repeats):
        key = first + rep * 1_000_003
        for width in widths if rep % 2 == 0 else reversed(widths):
            run = timed(links, native, key, width)
            rows.append(check(links, key, width, run))
            print(len(links), width, rep, round(rows[-1]['total'], 5), flush=True)
    if digest != hashlib.sha256(links).hexdigest():
        raise AssertionError('Address lists changed')
    return dict(population=len(links), graph_sha256=digest, copies=copies, times=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--copies', nargs='+', type=int, default=[1, 5, 50])
    parser.add_argument('--widths', nargs='+', type=int, default=[512, 4096])
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base, seed, cycle = head.network(args.checkpoint)
    if (args.out.exists() or base.shape[1] != 100 or len(base) > 20_000
            or min(args.copies) < 1 or max(args.copies)*len(base) > 1_000_000
            or len(set(args.copies)) != len(args.copies) or not 1 <= args.repeats <= 8
            or len(set(args.widths)) != len(args.widths) or not 2 <= min(args.widths) <= max(args.widths) <= 4096
            or len(args.copies)*len(args.widths)*args.repeats > 72):
        parser.error('Choose unused output, distinct populations and a short series')
    if os.name == 'nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    from emergent_money.legacy_search_backend import _load_native_search_module

    device = _load_native_search_module()
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'), tower.AwakeGuard():
        data = dict(scope=__doc__, script=tower.digest(Path(__file__)), schema=1,
                    priority=tower.priority(), native=tower.native(),
                    base=len(base), seed=seed, cycle=cycle, panels=[], completed=False)
        for copies in args.copies:
            data['panels'].append(panel(base, seed, cycle, copies, args.widths, args.repeats, device))
            tower.save(args.out, data)
        data['completed'] = True
        tower.save(args.out, data)


if __name__ == '__main__':
    main()
