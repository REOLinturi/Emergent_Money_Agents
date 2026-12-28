"""Cross-check per-partner competition counts against the full day audit on 10k."""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path

import numpy as np

from scripts import gpu_buyer_pressure as pressure
from scripts.gpu_buyer_pressure import day, g, population, resident, tower, turn


def by_partner(log, owners, links, stage, packed):
    """Regroup a chronological tape without relying on purchase ordering."""
    size, k = len(owners), links.shape[1]
    g.need(packed.shape == (size, k) and stage in (0, 1)
           and log.ndim == 2 and log.shape[1] == 14, 'Wrong tape shape')
    row, slot = log[:, 13].astype(np.int32), log[:, 4].astype(np.int32)
    g.need(np.array_equal(log[:, 13], row) and np.array_equal(log[:, 4], slot)
           and np.all((row >= 0) & (row < size)) and np.all((slot >= 0) & (slot < k)),
           'Out-of-range buyer or slot')
    g.need(np.array_equal(log[:, 0], owners[row]) and np.all(log[:, 1] == 2-stage) and
           np.array_equal(log[:, 2], links[owners[row], slot]), 'Mismatched contact')
    index = row*k+slot
    counts = []
    for shift, hits in [(0, index), (16, index[log[:, 6] == 0]), (32, index[log[:, 6] == 7])]:
        expected = np.bincount(hits, minlength=size*k)
        g.need(np.array_equal(expected, (packed.ravel() >> shift) & 65535),
               'Wrong per-partner counters')
        counts.append(len(hits))
    return counts


def audit(cp, module, b, seed):
    links, back = b['links'], b['back']
    plans, _ = population.fast_batches(links, seed+1, 512)
    check = turn.single.audit_plan(links, plans)
    obs = pressure.Observed(cp, module, turn.B)
    book = turn.Book(cp, obs, b, links, back, plans, 80)
    tape = (cp.empty((book.width, 10000, 13), cp.float64), cp.zeros(1, cp.int32),
            cp.empty((book.width, 10000), cp.int32))
    sums = np.zeros((2, 3), dtype=np.int64)
    book.reset()

    def compare(name, current, ids):
        if name.startswith('trade'):
            stage = int(name[-1])
            log = turn.collect(cp, current, ids, tape)
            sums[stage] += by_partner(log, ids.get(), links, stage, obs.counts[ids, stage].get())

    for ids in book.labels:
        book.visit(ids, compare, tape)
    totals = book.validate()
    g.need(np.array_equal(sums.sum(0), [totals[k] for k in ('attempts', 'trades', 'stale')])
           and np.array_equal(sums[:, 1], [totals['consumption'], totals['inventory']]),
           'Inconsistent ordered-trace totals')
    return dict(order=check['order'], sizes=check['sizes'], groups=check['groups'],
                totals=totals, partner_cells=turn.B*2*100, checked=sums.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    opt = parser.parse_args()
    if opt.out.exists() or opt.out.resolve().is_relative_to(opt.checkpoint.resolve()):
        parser.error('Choose an unused path outside the checkpoint')
    if os.name == 'nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'), tower.AwakeGuard():
        import cupy as cp

        host = tower.memory_windows()
        if (host and min(host.values()) < 9_000_000_000) or cp.cuda.runtime.memGetInfo()[0] < 6e9:
            raise MemoryError('Need room for trace comparison')
        meta = tower.read(opt.checkpoint/'manifest.json')
        g.need(meta['config']['population'] == turn.B and meta['width'] == 512 and
               meta['kernel'] == g.KERNEL and meta['cycle'] >= 500, 'Wrong checkpoint')
        src = pressure.program()
        module = day.precise(cp, src)
        engine, ref = resident.Archive(cp).restore(opt.checkpoint, day.Kernels(cp, 8, True, True))
        b = turn.seed(cp, ref, engine)
        del engine, ref
        turn.single.probe.clear(cp)
        data = audit(cp, module, b, 2281)
        data.update(schema=1, seed=2281, archive=meta['sha256'], day=meta['cycle'],
                    simulation_seed=meta['config']['seed'], kernel=g.sha(src.encode()),
                    priority=tower.priority(), script=tower.digest(Path(__file__)))
        print(data['checked'], g.publish_local(opt.out, data))


if __name__ == '__main__':
    main()
