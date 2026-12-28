"""Expand a sealed economy into an offline GPU load fixture, never a continuation."""
from __future__ import annotations

from dataclasses import fields, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.parallel_lab import day, population, resident
from scripts.parallel_lab.resident_trial import clear


def address_past(peers, previous, lifted):
    """Output-only previous counterparty: use the new slot if still linked."""
    n = len(peers)
    if np.any((previous < -1) | (previous >= n)):
        raise ValueError('Bad old id')
    copies = len(lifted) // n
    matched = (peers == previous[:, None]) & (previous[:, None] >= 0)
    ids = np.tile(previous, copies)
    valid = np.tile(matched.any(1), copies)
    ids[valid] = lifted[np.flatnonzero(valid), np.tile(matched.argmax(1), copies)[valid]]
    detached = ~valid & (ids >= 0)
    ids[detached] += np.repeat(np.arange(copies, dtype=np.int32) * n, n)[detached]
    return ids


def populate(cp, codec, dev, path, meta, copies):
    """Use the archive's native upload and round-trip every live history cell."""
    book = dev.pages
    n, k = meta['config']['population'], book.k
    if book.n != n * copies or book.check() != 0:
        raise ValueError('Expected empty expanded history')
    words, directory = book.args[:2]
    values = cp.empty(resident.BLOCK*k*200, cp.float32)
    later = cp.empty(values.size, cp.uint32)
    cells = 0
    with path.open('rb') as f:
        f.seek(meta['base_bytes'])
        src = resident.Stream(f)
        for group in resident.blocks(n):
            m = group.stop - group.start
            count = m * k
            masks = src.get((count, 7), np.uint32)
            ptr = resident.prefix(masks)
            size = int(ptr[-1])
            raw = src.get(size, np.float32)
            delta = resident.read_deltas(src, size)
            cells += size
            indexes = cp.asarray(ptr)
            for i in range(copies):
                start = (i*n + group.start)*k
                entries = slice(start, start+count)
                words[entries].set(masks)
                if size:
                    values[:size].set(raw)
                    later[:size].set(delta)
                    args = (day.I(start), day.I(count), indexes, values, later, *book.args)
                    codec.push(((m+63)//64,), (64,), args)
                    if not np.array_equal(directory[entries, 0].get(), np.diff(ptr)):
                        raise ValueError('Wrong number of live counters')
                    values[:size].fill(cp.nan)
                    later[:size].fill(0xffffffff)
                    codec.pull(((count+127)//128,), (128,), args)
                    if (not np.array_equal(values[:size].get().view(np.uint32), raw.view(np.uint32))
                            or not np.array_equal(later[:size].get(), delta)):
                        raise ValueError('History or pending increments changed')
        if f.tell() != meta['bytes'] or cells != meta['counts']['cells']:
            raise ValueError('Incomplete packed history')
    if book.check() != copies*meta['recorded']:
        raise ValueError('Page count changed')
    book.finished.fill(1)
    book.seeded.fill(1)
    return cells * copies


def prepare(cp, kernels, codec, folder: Path, copies):
    # Verify the original with the unmodified reader. Keep its GPU-backed
    # tables on the host while allocating the larger fixture, not two GPUs.
    return expand(cp, lambda: codec.restore(folder, kernels), copies, resident.fresh,
                  lambda target: day.Day(cp, kernels, target, width=512, both=True,
                                         fast_schedule=True, device_report=True),
                  lambda device: populate(cp, codec, device, folder / 'body.bin',
                                          json.loads((folder / 'manifest.json').read_bytes()), copies))


def expand(cp, restore, copies, fresh, allocate, history):
    """Same reassignment and transfers for either experimental history layout."""
    e, dev = restore()
    n = e.config.population
    if copies < 2 or n * copies > 100_000 or e.cycle < 100:
        raise ValueError('Expected a mature fixture of at most 100,000')
    state = {key: a if isinstance(a, np.ndarray) else a.get()
             for key, a in resident.state_tables(e, dev)}
    del dev
    clear(cp)
    src = state['links']
    if np.min(src) < 0:
        raise ValueError('Only full lists')
    expanded, reverse = population.lift(src, copies, e.config.seed + 1_000_003*e.cycle)
    if not np.array_equal(expanded % n, np.tile(src, (copies, 1))):
        raise AssertionError('Changed local contacts')
    del reverse
    target = fresh(replace(e.config, population=n * copies))
    device = allocate(target)
    total = {'market.cost_of_spoilage_in_time', 'market.cost_of_tce_in_time',
             'market.periodic_spoilage', 'market.periodic_tce_cost',
             'market.produced_this_period', 'market.recent_production',
             'market.consumer_count', 'market.producer_count', 'market.retailer_count'}
    for key, a in resident.state_tables(target, device):
        old = state[key]
        if key.startswith('market.'):
            if key not in total | {'market.average_price', 'market.previous_elastic_need', 'market.elastic_need'}:
                raise ValueError(key)
            a[:] = old * copies if key in total else old
        elif key == 'links':
            a.set(expanded)
            np.testing.assert_array_equal(a.get(), expanded)
        elif key == 'trade.proposal_target_agent':
            a[:] = address_past(src, old, expanded)
        else:
            if len(old) != n or len(a) != n * copies:
                raise ValueError(key)
            for i in range(copies):
                block = a[i*n:(i+1)*n]
                if isinstance(block, np.ndarray):
                    block[:] = old
                else:
                    block.set(old)
                    if not np.array_equal(old, block.get()):
                        raise ValueError('Private state mismatch: '+key)
    for field in fields(e.state.market):
        value = getattr(e.state.market, field.name)
        if not isinstance(value, np.ndarray):
            if field.name in ('losers', 'total_stock_previous', 'total_cost_of_tce_in_time',
                              'total_cost_of_spoilage_in_time'):
                value *= copies
            setattr(target.state.market, field.name, value)
    for field in resident.METRICS:
        setattr(target, field, getattr(e, field)*copies)
    target.cycle = device.cycle = e.cycle
    device.elastic.set(target.state.market.elastic_need)
    restored = history(device)
    device.export(target, full=False, after_step=True)
    resident.validate_links(target.state.friend_id)
    device.at_boundary = target
    return target, device, dict(copies=copies, history_cells=restored,
                                graph_sha256=sha256(expanded).hexdigest())
