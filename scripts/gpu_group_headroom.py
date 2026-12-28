"""CPU-only headroom of the directed GPU calendar; not a GPU timing test."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.parallel_lab import population


def network(folder: Path):
    meta = json.loads((folder / 'manifest.json').read_bytes())
    cfg = meta['config']
    n, k = cfg['population'], cfg['acquaintances']
    if not 1 <= k < n <= 1_000_000 or cfg['active_acquaintances'] != k:
        raise ValueError('Expected every contact to be active')
    pos = 0
    start = None
    for name, shape, dtype in meta['schema']:
        if dtype not in ('<i4', '<f4', '<f8', '|b1') or any(type(i) is not int or i < 1 for i in shape):
            raise ValueError('Unexpected state format')
        if name == 'links':
            if start is not None or shape != [n, k] or dtype != '<i4':
                raise ValueError('Bad address book dimensions')
            start = pos
        pos += math.prod(shape) * np.dtype(dtype).itemsize
    body = folder / 'body.bin'
    if start is None or pos != meta['base_bytes'] or body.stat().st_size != meta['bytes']:
        raise ValueError('Incomplete state')
    a = np.memmap(body, mode='r', dtype='<i4', offset=start, shape=(n, k)).copy()
    if a.min() < 0 or a.max() >= n:
        raise ValueError('Requires complete address books')
    return a, cfg['seed'], meta['cycle']


def overlap(links, groups):
    """Count (unordered owner pair, common contact) triples, not trades."""
    n, k = links.shape
    order = np.concatenate(groups)
    widths = np.array([len(z) for z in groups], dtype=np.int64)
    if widths.min() < 1 or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError('Incomplete group calendar')
    grade = np.empty(n, dtype=np.int32)
    grade[order] = np.repeat(np.arange(len(groups)), widths)
    pairs = unique = peak = repeated = 0
    for j, owners in enumerate(groups):
        peers = links[owners].ravel()
        if np.any(grade[peers] == j):
            raise ValueError('Contact is simultaneously an owner')
        _, fan = np.unique(peers, return_counts=True)
        peak = max(peak, int(fan.max()))
        pairs += int(fan @ fan) - len(peers)
        repeated += len(peers) - int(np.count_nonzero(fan == 1))
        unique += len(fan)
    total_pairs = int(widths @ widths) - n
    return dict(groups=len(groups), mean=n / len(groups), peak=int(widths.max()),
                max_in_group=peak, different_addresses=unique,
                shared_address_share=repeated / (n * k),
                common_per_owner=pairs / n, common_triples=pairs // 2,
                common_per_pair=pairs / total_pairs if total_pairs else None)


def measure(links, seed, cycle, copies, widths):
    if copies < 1 or len(links) * copies > 1_000_000:
        raise ValueError('Out of scope')
    if not widths or min(widths) < 1 or max(widths) > 8192:
        raise ValueError('Invalid width')
    calendar_seed = seed + 1_000_003 * cycle
    if copies > 1:
        links, back = population.lift(links, copies, calendar_seed)
        del back
    n, k = links.shape
    incoming = np.bincount(links.ravel(), minlength=n)
    common = int(incoming @ incoming) - n * k
    # Draw exactly the production permutation once and reuse the uncut
    # colour classes. Splitting sorted groups would change membership.
    from emergent_money.legacy_search_backend import _load_native_search_module

    rng = np.random.default_rng(calendar_seed)
    perm = rng.permutation(n).astype(np.int32)
    colours, degrees = _load_native_search_module().lab_directed_groups(links, perm)
    if not np.array_equal(degrees, incoming):
        raise ValueError('Incoming mismatch')
    post_permutation = rng.bit_generator.state
    results = []
    for width in widths:
        rng.bit_generator.state = post_permutation
        groups, stats = population._groups(rng, perm, colours, width, degrees)
        data = overlap(links, groups)
        results.append(dict(width=width, colours=stats['colours'], **data))
    return dict(n=n, k=k, copies=copies, cycle=cycle, seed=seed, calendar_seed=calendar_seed,
                graph_sha256=hashlib.sha256(links).hexdigest(),
                peak_degree=int(incoming.max()), random_pair_common=common / (n * (n - 1)),
                schedules=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--copies', type=int, nargs='+', default=[1])
    parser.add_argument('--widths', type=int, nargs='+', default=[512, 1024, 2048, 4096])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose an unused output path')
    rows = []
    for path in args.checkpoints:
        links, seed, cycle = network(path)
        for copies in args.copies:
            row = measure(links, seed, cycle, copies, args.widths)
            rows.append(row)
            print(row['n'], seed, cycle, 'copies', copies, 'groups',
                  [x['groups'] for x in row['schedules']], flush=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(dict(schema=1, scope='directed calendar; copies>1 are lifts, not economies; no timings',
                       rows=rows), f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
