"""Sample original inventory searches for independent CPU/CUDA replay (no simulation fork)."""
import argparse
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority


def width(goods, slots):
    # actor, end offset, active needs, own offers, supply/accept, packed quote inputs
    return 10 + 3 * goods + slots * (9 + 5 * goods)


def capture(path, count, dest, workers):
    e = load_checkpoint(path)
    snap = e.step()
    n, slots = e.config.goods, e.config.acquaintances
    if not check_live(e) or e._native_basket_execution['rayon_workers'] != workers:
        raise ValueError(e._native_basket_execution)
    rows = np.asarray(e._parallel_samples, np.uint32).reshape(-1, width(n, slots))
    keys = np.asarray(e._parallel_keys, np.uint64)
    assert rows[-1, 1] == len(keys) and len(rows) == min(count, e.config.population)
    assert np.all(rows[1:, 0] > rows[:-1, 0])
    with dest.open('xb') as stream:
        np.savez(stream, rows=rows, keys=keys, goods=n, contacts=slots)
    print(path, e.cycle, rows.shape, len(keys), flush=True)
    return dict(checkpoint=str(path), step=e.cycle, shape=list(rows.shape), goods=n, contacts=slots,
                positive=len(keys), file=str(dest), attempts=snap.proposed_trade_count,
                trades=snap.accepted_trade_count, source=digest(path/'checkpoint_latest.npz'),
                sha256=digest(dest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--count', type=int, default=512)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    _worker_setup(args.workers)
    os.environ.update(EM_LAB_CAPTURE=str(args.count), EM_NATIVE_BASKET_SEARCH='optimized',
                      EM_PRICE_LIVE='1')
    report = dict(scope='first inventory rankings after production; offline samples only',
                  binary=digest(native_binary_path()), priority=priority(), workers=args.workers,
                  count=args.count, panels=[])
    with AwakeGuard():
        for i, path in enumerate(args.checkpoints):
            report['panels'].append(capture(path, args.count, args.folder/f'p{i}.npz', args.workers))
            _atomic_write_json(args.out, report)


if __name__ == '__main__':
    main()
