"""Exact lab calendar: validate GPU colour vectors against host first_fit before use.

No production entry point. Every sample includes host shuffling, graph upload,
group assembly, verification of kernel status and downloads. Reference timings
are performed serially and include the same host grouping.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import gpu_calendar_timing as cpu, gpu_group_headroom as head
from scripts.parallel_lab import population, tower


SRC = Path(__file__).with_suffix('.cu')
MAX_LEVEL = 512
CHUNK = 64
I = np.int32


def kernel_digest():
    return hashlib.sha256(SRC.read_text(encoding='utf-8').encode()).hexdigest()


def budget(n, k):
    if not 1 <= k <= 128 or not 1 <= n <= 1_000_000:
        raise ValueError('Calendar dimensions')
    return 8*n*k + 64*n + 256_000_000


class DAG:
    def __init__(self, cp, n, k):
        need = budget(n, k)
        cp.get_default_memory_pool().free_all_blocks()
        free = int(cp.cuda.runtime.memGetInfo()[0])
        if free < 1_000_000_000 + need:
            raise MemoryError('Insufficient free GPU memory')
        self.cp, self.n, self.k = cp, n, k
        self.module = cp.RawModule(code=SRC.read_text(encoding='utf-8'), backend='nvrtc')
        for field in ('rank_ids', 'degrees', 'roots', 'advance', 'prefix', 'fill'):
            setattr(self, field, self.module.get_function(field))
        self.links = cp.empty((n,k), I)
        self.next = cp.empty(n*k, I)
        self.first = cp.zeros(n+1, I)
        self.mask = cp.empty(n, cp.uint64)
        self.err = cp.zeros(1, I)
        self.ends = cp.empty(MAX_LEVEL+2, I)
        for key in ('perm','rank','out','incoming','queue','answer','before','cursor'):
            setattr(self, key, cp.empty(n, I))

    def solve(self, links, perm):
        n, k, cp = self.n, self.k, self.cp
        if (links.shape != (n,k) or links.dtype != I or perm.dtype != I or perm.shape != (n,)
                or not links.flags.c_contiguous or not perm.flags.c_contiguous):
            raise ValueError('Invalid calendar input')
        self.err.fill(0)
        if isinstance(links, cp.ndarray):
            if links.device.id != self.links.device.id:
                raise ValueError('Different GPU')
            book = links
        else:
            book = self.links
            book.set(links)
        self.perm.set(perm)
        self.rank.fill(-1)
        self.answer.fill(-1)
        for a in (self.out, self.incoming, self.mask, self.ends, self.before):
            a.fill(0)
        grid = ((n+127)//128,)
        self.rank_ids(grid,(128,), (I(n), self.perm, self.rank, self.err))
        self.degrees(((n+3)//4,), (128,), (I(n), I(k), book, self.rank,
                                         self.incoming, self.before, self.out, self.err))
        if self.err.get().item():
            raise ValueError('Invalid, duplicate or self address or permutation')
        cp.cumsum(self.out, dtype=I, out=self.first[1:])
        cp.copyto(self.cursor, self.first[:-1])
        self.fill(((n*k+127)//128,), (128,), (I(n), I(k), book, self.rank, self.next, self.cursor))
        self.roots(grid, (128,), (I(n), self.before, self.queue, self.ends))
        for start in range(0, MAX_LEVEL, CHUNK):
            for level in range(start, start+CHUNK):
                self.advance((min(1024,(n+3)//4),), (128,), (I(level), self.first, self.next,
                    self.rank, self.before, self.queue, self.ends, self.mask, self.answer, self.err))
                self.prefix((1,), (1,), (I(level), self.ends))
            if int(self.ends[start+CHUNK].get()) == n:
                break
        elapsed = self.ends[:start+CHUNK+1].get()
        count = np.searchsorted(elapsed, n)
        fallback = None
        if self.err.get().item():
            fallback = 'wide'
        elif elapsed[-1] != n:
            fallback = 'deep'
        if fallback:
            return None, None, dict(fallback=fallback)
        result = self.answer.get()
        if result.min() < 0:
            raise AssertionError('Missing vertex in complete calendar')
        return result, self.incoming.get(), dict(fallback=None, levels=int(count),
                                                 peak=int(np.diff(elapsed).max()))


def solve_or_host(device, links, perm, native):
    colour, received, info = device.solve(links, perm)
    if info['fallback']:
        source = links.get() if not isinstance(links, np.ndarray) else links
        colour, received = native.lab_directed_groups(source, perm)
    return colour, received, info


class Schedule:
    """A laboratory instance only. Bind to a Day after its validated restore."""

    def __init__(self, dev, audit):
        from emergent_money.legacy_search_backend import _load_native_search_module

        self.native = _load_native_search_module()
        self.dev = dev
        self.audit = audit
        self.checks = self.fallback = 0
        self.gpu = DAG(dev.cp, int(dev.p), int(dev.k))
        self.previous = dev.schedule
        dev.schedule = self.draw

    def draw(self, engine):
        d = self.dev
        if not d.fast_schedule or d.width < 2:
            raise ValueError('Only grouped G60 days')
        rng = np.random.default_rng(d.config.seed + d.cycle * 1_000_003)
        perm = rng.permutation(int(d.p)).astype(I)
        colours, degrees, details = solve_or_host(self.gpu, d.links, perm, self.native)
        self.fallback += int(details['fallback'] is not None)
        groups, stats = population._groups(rng, perm, colours, d.width, degrees)
        order = np.concatenate(groups)
        widths = np.array([len(group) for group in groups], I)
        if self.audit:
            original, lengths, _ = self.previous(engine)
            exp, received = self.native.lab_directed_groups(engine.state.friend_id, perm)
            if (not np.array_equal(order, original) or not np.array_equal(widths, lengths)
                    or not np.array_equal(colours, exp) or not np.array_equal(received, degrees)):
                raise AssertionError('Changed owner, group, colour or nomination count')
            self.checks += 1
        return order, widths, stats

    def close(self):
        del self.dev.schedule
        self.dev = self.previous = self.gpu = None


def timed(device, links, native, key, width):
    start = perf_counter()
    rng = np.random.default_rng(key)
    perm = rng.permutation(len(links)).astype(I)
    shuffle = perf_counter()
    colours, degree, details = solve_or_host(device, links, perm, native)
    grouped = perf_counter()
    groups, stats = population._groups(rng, perm, colours, width, degree)
    ordered = np.concatenate(groups)
    widths = np.asarray([len(group) for group in groups], I)
    end = perf_counter()
    times = dict(shuffle=shuffle-start, colour=grouped-shuffle, order=end-grouped, total=end-start)
    return (ordered, widths, stats, times), details, (perm, colours, degree)


def corners(cp, native):
    # Include the 141-colour spill case from bookings.rs.
    cases = dict(single=np.array([[2],[2],[-1],[2],[2]], I),
                 popular=np.zeros((600,1), I), empty=np.full((131,100), -1, I),
                 deep=np.arange(-1,599,dtype=I)[:,None])
    cases['popular'][0] = -1
    for n in (31,127,141):
        cases[str(n)] = (np.arange(n, dtype=I)[:,None] + np.arange(1,(n+1)//2, dtype=I))%n
    summary = {}
    for key, links in cases.items():
        gpu = DAG(cp, *links.shape)
        perm = np.arange(len(links), dtype=I)
        a,b,info = solve_or_host(gpu, links, perm, native)
        c,d = native.lab_directed_groups(links, perm)
        if not np.array_equal(a,c) or not np.array_equal(b,d):
            raise AssertionError('Wrong calendar: '+key)
        if info['fallback'] != {'deep':'deep','127':'wide','141':'wide'}.get(key):
            raise AssertionError('Unexpected fallback: '+key)
        summary[key] = dict(info, colours=int(c.max())+1, incoming=int(d.max()))
    invalid = [([[1,1],[-1,-1]],[0,1]), ([[0,1],[-1,-1]],[1,0]),
               ([[2,-1],[-1,-1]],[0,1]), ([[-2,-1],[-1,-1]],[0,1]),
               ([[-1,1],[-1,-1]],[0,0]), ([[-1,1],[-1,-1]],[0,2])]
    gpu = DAG(cp,2,2)
    for links, order in invalid:
        try:
            gpu.solve(np.array(links,I), np.array(order,I))
        except ValueError:
            continue
        raise AssertionError('Invalid calendar accepted')
    summary['invalid_rejected'] = len(invalid)
    summary['changing'] = changes(cp, native)
    return summary


def changes(cp, native):
    """Replace one address per owner per day, in the same resident array."""
    n, k = 509, 100
    gpu = DAG(cp, n, k)
    rng = np.random.default_rng(2161)
    orders = np.array([rng.permutation(n-1)[:k+12] for _ in range(n)], I)
    nominees = (np.arange(n, dtype=I)[:, None]+1+orders)%n
    links = np.full((n,k), -1, I)
    active = cp.asarray(links)
    for day in range(k+13):
        if day:
            slot = (day-1)%k
            links[:,slot] = nominees[:,day-1]
            active[:,slot] = cp.asarray(links[:,slot])
        perm = rng.permutation(n).astype(I)
        a,b,info = solve_or_host(gpu, active, perm, native)
        c,d = native.lab_directed_groups(links, perm)
        if (info['fallback'] or not np.array_equal(a,c) or not np.array_equal(b,d) or
                not np.array_equal(active.get(), links)):
            raise AssertionError('Stale or changed address in calendar')
    return dict(graphs=k+13, owners=n, slots=k, replacements=12*n, mismatches=0)


def one(cp, native, links, seed, cycle, copies, widths, repeats):
    key = seed + cycle * 1_000_003
    if copies > 1:
        links, back = population.lift(links, copies, key)
        del back
    n,k = links.shape
    dag = DAG(cp,n,k)
    origin = hashlib.sha256(links).hexdigest()
    rows = []
    for rep in range(-1, repeats):
        draw = key + 1_000_003*max(0,rep)
        for width in widths if rep%2 == 0 else reversed(widths):
            if rep%2 == 0:
                old = cpu.timed(links, native, draw, width)
            candidate, details, (perm, colours, degree) = timed(dag, links, native, draw, width)
            if rep%2 != 0:
                old = cpu.timed(links, native, draw, width)
            expected, incoming = native.lab_directed_groups(links, perm)
            if (not np.array_equal(expected,colours) or not np.array_equal(incoming,degree)
                    or not np.array_equal(old[0], candidate[0]) or not np.array_equal(old[1], candidate[1])
                    or old[2]['mean_friends'] != 100):
                raise AssertionError('Changed directed schedule')
            if rep >= 0:
                row = dict(seed=draw, width=width, cpu=old[-1], gpu=candidate[-1], **details,
                           groups=len(candidate[1]), colours=int(colours.max())+1,
                           order_hash=hashlib.sha256(candidate[0]).hexdigest(),
                           widths_hash=hashlib.sha256(candidate[1]).hexdigest())
                rows.append(row)
                print(n, width, rep, row['groups'], details, round(row['cpu']['total'],5),
                      round(row['gpu']['total'],5), flush=True)
    if origin != hashlib.sha256(links).hexdigest():
        raise AssertionError('Changed fixture')
    return dict(population=n, copies=copies, graph_sha256=origin, samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--copies', nargs='+', type=int, default=[1,5,50])
    parser.add_argument('--widths', nargs='+', type=int, default=[512,4096])
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base, seed, cycle = head.network(args.checkpoint)
    if (args.out.exists() or base.shape[1] != 100 or len(base)>20_000
            or min(args.copies) < 1 or max(args.copies)*len(base) > 1_000_000
            or len(set(args.copies)) != len(args.copies) or not 1 <= args.repeats <= 8
            or len(set(args.widths)) != len(args.widths) or not 2 <= min(args.widths) <= max(args.widths) <= 4096
            or len(args.copies)*len(args.widths)*args.repeats > 72):
        parser.error('Choose unused output, distinct populations and a short series')
    if os.name == 'nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    from emergent_money.legacy_search_backend import _load_native_search_module

    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'), tower.AwakeGuard():
        import cupy as cp

        native = _load_native_search_module()
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        data = dict(scope=__doc__, script=tower.digest(Path(__file__)), schema=1,
                    priority=tower.priority(), native=tower.native(), kernel=kernel_digest(),
                    gpu=props['name'].decode(), sm=int(props['multiProcessorCount']),
                    base=len(base), seed=seed, cycle=cycle, panels=[], completed=False)
        data['corners'] = corners(cp, native)
        print(data['corners'], flush=True)
        for copies in args.copies:
            data['panels'].append(one(cp, native, base, seed, cycle, copies, args.widths, args.repeats))
            tower.save(args.out, data)
        data['completed'] = True
        tower.save(args.out, data)


if __name__ == '__main__':
    main()
