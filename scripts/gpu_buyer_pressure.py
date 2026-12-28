"""Offline buyer competition on lifted G60 days. Never used to choose a trade."""

from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path

import numpy as np

from scripts import gpu_exchange as g, gpu_scale_turn as turn
from scripts.parallel_lab import day, population, resident, tower


def program():
    source = turn.program()
    # Every block writes only its own buyer's 100 directed slots. Nothing
    # reads these counts until the entire day is over. No new locks.
    hooks = (
        ('int spin_limit;', 'int spin_limit; Key* pressure;'),
        ('unsigned* top,unsigned capacity', 'unsigned* top,unsigned capacity,Key* pressure'),
        ('bank{locks,balances,serial,tickets,misses,spins',
         'bank{locks,balances,serial,tickets,misses,spins,pressure'),
        ('atomicExch(bank.locks+p,0);', '''atomicExch(bank.locks+p,0);
    // Each field <= the unmodified 10,000 attempts per turn.
    const Key at=(Key(actor)*2+int(m.inventory))*m.k+s;
    bank.pressure[at]+=1ull + (Key(b.paid!=0)<<16)
                         + (Key(result==2)<<32) + (Key(blocked!=0)<<48);'''),
    )
    for before, after in hooks:
        g.need(source.count(before) == 1, 'Unexpected G60 claim or signature')
        source = source.replace(before, after)
    return source


class Observed:
    def __init__(self, cp, module, n):
        self.module = module
        self.counts = cp.zeros((n, 2, 100), cp.uint64)

    def get_function(self, name):
        fn = self.module.get_function(name)
        if name != 'inventory':
            return fn

        def record(grid, block, args):
            g.need(int(args[2]) == 10000 and int(args[1]) == 100, 'Wrong limits')
            fn(grid, block, (*args, self.counts))

        return record


def fields(packed, status):
    g.need(packed.dtype == np.uint64 and packed.ndim == 2 and
           status.shape == (len(packed), 3), 'Bad observer layout')
    values = tuple(((packed >> shift) & 65535).astype(np.int32) for shift in (0, 16, 32, 48))
    attempts, paid, stale, waited = values
    g.need(np.all(paid+stale <= attempts) and np.all(waited <= attempts) and
           np.all((status >= 0) & (status <= 10000)), 'Impossible contact totals')
    g.need(np.array_equal(np.column_stack([x.sum(1) for x in values[:3]]), status),
           'Receipt mismatch by buyer or stage')
    return values


def pairs(links, present, extent):
    """Pairs of different buyers who used the same seller, summed over sellers.

    For the null each buyer independently draws its observed number of
    distinct sellers without replacement from its own list. Two buyers
    jointly draw a shared seller with probability (d1/k)*(d2/k).
    """
    k = links.shape[1]
    actual = np.bincount(links[present], minlength=extent)
    g.need(len(actual) == extent, 'Unknown counterparty')
    expected_numerator = np.bincount(links.ravel(),
                                     np.repeat(present.sum(1), k), minlength=extent)
    # Sums of integer weights fit exactly in a double for a group of 4096.
    weights = expected_numerator.astype(np.int64)
    numerator = int(weights@weights - k*np.square(present.sum(1)).sum())
    g.need(numerator >= 0 and not numerator % 2, 'Invalid pair weights')
    return dict(edges=int(actual.sum()), shared_edges=int(actual[actual > 1].sum()),
                peak=int(actual.max()), pairs=int(actual@(actual-1))//2,
                null_pairs_x_k2=numerator//2), actual


def add_stats(dest, counts):
    for k, v in counts.items():
        dest[k] = max(dest.get(k, 0), v) if k == 'peak' else dest.get(k, 0)+v


def check_graph(links, groups):
    n, k = links.shape
    ordered = np.concatenate(groups)
    g.need(1 <= k <= 100 and n <= 1_000_000 and len(ordered) == n
           and all(0 < len(x) <= 4096 for x in groups)
           and np.array_equal(np.sort(ordered), np.arange(n)), 'Invalid calendar')
    block = np.empty(n, np.int32)
    block[ordered] = np.repeat(np.arange(len(groups)), [len(x) for x in groups])
    for first in range(0, n, 20000):
        a = links[first:first+20000]
        g.need(a.min() >= 0 and a.max() < n and np.all(np.diff(np.sort(a, axis=1), axis=1) > 0),
               'Missing or duplicate contact')
        g.need(np.all(block[a] != block[first:first+len(a), None]), 'Direct peers share a group')


def concentration(degree):
    n = len(degree)
    top = max(1, n//100)
    total = int(degree.sum())
    ss = sum(int(d)**2 for d in degree)
    return dict(total=total, peak=int(degree.max()), sum_sq=ss,
                pairs=(ss-total)//2, unique=int(np.count_nonzero(degree)),
                top_count=int(np.partition(degree, n-top)[n-top:].sum()), top_n=top)


def measure(links, groups, packed, status):
    """Aggregate only; one address per directed edge, two distinct phases."""
    check_graph(links, groups)
    n, k = links.shape
    g.need(packed.shape == (n, 2, k) and status.shape == (2, n, 3), 'Incomplete day')
    day_counts = np.zeros((2, 3, n), dtype=np.int64)
    book = np.bincount(links.ravel(), minlength=n)
    stats = [dict(tried={}, settled={}) for _ in range(2)]
    listed = {}
    for ids in groups:
        a = links[ids]
        # Dense indices only for the sellers present in this group.
        who, local, listed_degree = np.unique(a, return_inverse=True, return_counts=True)
        local = local.reshape(a.shape)
        multiple = listed_degree > 1
        add_stats(listed, dict(edges=a.size, shared_edges=int(listed_degree[multiple].sum()),
                               peak=int(listed_degree.max()),
                               pairs=int(listed_degree@(listed_degree-1))//2))
        for stage, record in enumerate(stats):
            attempts, sales, stale, waited = fields(packed[ids, stage], status[stage, ids])
            tries, guests = pairs(local, attempts > 0, len(who))
            sold, customers = pairs(local, sales > 0, len(who))
            add_stats(record['tried'], tries)
            add_stats(record['settled'], sold)
            with_others = guests[local] > 1
            g.need(not stale[~with_others].any() and not waited[~with_others].any(),
                   'Refresh or lock delay without a second initiator')
            sale_counts = np.bincount(local.ravel(), sales.ravel(), minlength=len(who)).astype(np.int64)
            day_counts[stage, 0, who] += guests
            day_counts[stage, 1, who] += customers
            day_counts[stage, 2, who] += sale_counts
            add_stats(record, dict(attempts=int(attempts.sum()), sales=int(sales.sum()),
                                   stale=int(stale.sum()), waited=int(waited.sum()),
                                   listed_shared_attempts=int(attempts[multiple[local]].sum()),
                                   tried_shared_attempts=int(attempts[with_others].sum()),
                                   listed_shared_sales=int(sale_counts[multiple].sum()),
                                   settled_shared_sales=int(sale_counts[customers > 1].sum())))
    listed['day'] = concentration(book)
    for record, (tried, sold, visits) in zip(stats, day_counts, strict=True):
        g.need(np.all(sold <= tried) and np.all(tried <= book) and np.all(sold <= visits)
               and visits.sum() == record['sales'], 'Incomplete day of transactions')
        for side, counts in [('tried', tried), ('settled', sold)]:
            data = record[side]
            data['day'] = concentration(counts)
            g.need(data['day']['total'] == data['edges'] and data['day']['pairs'] >= data['pairs']
                   and data['pairs'] <= listed['pairs'], 'Invalid buyer pairs')
        record['daily_sales'] = concentration(visits)
    return dict(listed=listed, consumption=stats[0], inventory=stats[1])


def run(cp, module, source, copies, width, seed):
    turn.single.probe.clear(cp)
    links, back = population.lift(source['links'], copies, seed)
    plan, graph = population.fast_batches(links, seed+1, width)
    n = len(links)
    check = turn.single.audit_plan(links, plan)
    g.need(graph['mean_friends'] == 100 and check['maximum'] <= width, 'Unexpected graph')
    obs = Observed(cp, module, n)
    book = turn.Book(cp, obs, source, links, back, plan, 80)
    book.reset()
    for ids in book.labels:
        book.visit(ids)
    proof = book.validate()
    status = book.status.get()
    packed = obs.counts.get()
    del book, obs
    turn.single.probe.clear(cp)
    stats = measure(links, plan, packed, status)
    g.need(stats['listed']['shared_edges'] == round(n*100*check['shared'])
           and stats['listed']['pairs'] == round(n*check['common_per_owner']/2), 'Contact pressure mismatch')
    for key in ('attempts', 'stale', 'sales'):
        g.need(stats['inventory'][key]+stats['consumption'][key]
               == proof['trades' if key == 'sales' else key], 'Wrong aggregate')
    return dict(n=n, width=width, links=g.sha(links), back=g.sha(back), **check,
                totals=proof, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--copies', type=int, nargs='+', choices=(1, 10, 100), default=[1])
    parser.add_argument('--widths', type=int, nargs='+', choices=(512, 2048, 4096), default=[512])
    parser.add_argument('--out', type=Path, required=True)
    opt = parser.parse_args()
    if (opt.out.exists() or opt.out.resolve().is_relative_to(opt.checkpoint.resolve()) or
            len(set(opt.copies)) != len(opt.copies) or len(set(opt.widths)) != len(opt.widths)):
        parser.error('Choose an unused path and distinct dimensions')
    if os.name == 'nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'), tower.AwakeGuard():
        import cupy as cp

        n = max(opt.copies)*turn.B
        peak = turn.safety(n, max(opt.widths), 80)+1600*n
        host = tower.memory_windows()
        if host and min(host.values()) < 8_000_000_000+n*12500:
            raise MemoryError('Insufficient memory for recording and reading the graph')
        if cp.cuda.runtime.memGetInfo()[0] < peak*1.07+500_000_000:
            raise MemoryError('Insufficient free GPU memory')
        archive = tower.read(opt.checkpoint/'manifest.json')
        g.need(archive['config']['population'] == turn.B and archive['width'] == 512 and
               archive['kernel'] == g.KERNEL and archive['cycle'] >= 500, 'Wrong checkpoint')
        src = program()
        module = day.precise(cp, src)
        oracle = day.program(8, True, True)+'\n'+turn.ORDER.read_text(encoding='utf-8')
        replay = day.precise(cp, oracle).get_function('audit_sales')
        base = day.Kernels(cp, 8, True, True)
        doc = dict(schema=1, scope=__doc__, seed=2281, archive=archive['sha256'],
                   simulation_seed=archive['config']['seed'], day=archive['cycle'],
                   kernel=g.sha(src.encode()), observer_base=g.sha(turn.program().encode()),
                   standard=base.sha256, oracle=g.sha(oracle.encode()), priority=tower.priority(),
                   gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode(),
                   script=tower.digest(Path(__file__)), rows=[])
        for name, verifier in [('independent', None), ('competition', replay)]:
            turn.single.probe.clear(cp)
            engine, ref = resident.Archive(cp).restore(opt.checkpoint, base)
            b = turn.seed(cp, ref, engine)
            obs = Observed(cp, module, turn.B)
            proof = turn.verify(cp, engine, ref, obs, b, turn.B, 80, verifier)
            for stage in range(2):
                fields(obs.counts[:, stage].get(), ref.status[stage].get())
            doc[name] = proof
            print(name, proof, flush=True)
            del ref, engine, obs
            if verifier is None:
                del b
        for copies in opt.copies:
            for width in opt.widths:
                row = run(cp, module, b, copies, width, doc['seed'])
                doc['rows'].append(row)
                print(row['n'], width, row['totals']['trades'], row['inventory']['settled']['pairs'],
                      flush=True)
        print(g.publish_local(opt.out, doc))


if __name__ == '__main__':
    main()
