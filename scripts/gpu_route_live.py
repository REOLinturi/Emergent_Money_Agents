"""Disposable G60 route accounting with live receipt offload, one window.

'check' shadows the original observer on identical trades. 'host' uses
only the split book. Results are short restored-state probes, not a
population study. No public receipt is accepted or generated here.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import gpu_route_tiles as rt, gpu_width_probe as probe
from scripts.parallel_lab import day, money_flow as money, resident, tower

I = np.int32
OBSERVER = '294b11278f48bb99adb4cc42650367d33f824ca183c5221d5f97d3cb421b5330'
BASE = '5c2184051d280ff0c174f4248de810052ec1484e24909949926fbd31fd2dc29f'


def daily_only(source):
    """Keep the original day counters and ABI; replace the window updates."""
    if hashlib.sha256(source.encode()).hexdigest() != OBSERVER:
        raise ValueError('Check the new observer before splitting')
    body = source[:source.index('// Credit even an impossible reversal')]
    updates = ('const Book bank{','bank.leg(', 'atomicAdd(ledger+')
    if sum(s.strip().startswith(updates) for s in body.splitlines()) != 11:
        raise ValueError('Unexpected daily observer')
    body = '\n'.join(s for s in body.splitlines() if not s.strip().startswith(updates))
    return body


DAILY_FIELDS = (('cash',(2,-1,100),np.float64), ('ask',(-1,100),np.float32),
                ('start',(-1,100),np.float64), ('flags',(-1,100),np.int32),
                ('first',(2,-1,100),np.int32), ('pair_goods',(-1,100,4),np.uint32))


def allocate_daily(cp,n,scratch=None):
    """Only buffers overwritten unconditionally in MoneyBook.begin."""
    data={}
    used=0
    if scratch is not None:
        if (scratch.dtype!=cp.float32 or scratch.ndim!=1 or not scratch.flags.c_contiguous
                or scratch.nbytes!=5600*n):
            raise ValueError('Unsafe daily scratch')
    for k,dims,dtype in DAILY_FIELDS:
        shape=tuple(n if d==-1 else d for d in dims)
        length=int(np.prod(shape))*np.dtype(dtype).itemsize//4
        if scratch is None:
            data[k]=cp.empty(shape,dtype)
        else:
            data[k]=scratch[used:used+length].view(dtype).reshape(shape)
        used+=length
    if used!=n*1400:
        raise ValueError('Review daily field sizes')
    return data


class Compact(rt.Recording):
    """Use the unmodified capture signature and daily begin/end checks."""

    def __init__(self, dev, module, slim, stream, *, shadow=None,slips=False,shared=False):
        cp = self.cp = dev.cp
        self.n = n = int(dev.p)
        money.capacity(n)
        if (dev.trace_limit or dev.recognise or not dev.both or not dev.readout
                or not dev.fun.dated or dev.fun.half or int(dev.g)!=100 or int(dev.k)!=100
                or stream.n != n or stream.pos):
            raise ValueError('Expected an untraced Both 100/100 window')
        self.size = 1
        self.audit = False
        self.count_legs = slim.get_function('count_legs')
        self.finish_daily = slim.get_function('finish_daily')
        self.fault = cp.zeros(1,I)
        # ABI placeholders cannot receive window postings in daily_only.
        self.keys = cp.empty(1,cp.uint64)
        self.sent = self.got = self.ledger = cp.empty(1,cp.float64)
        self.made = cp.empty((n,100),cp.float64)
        scratch=None
        if shared:
            if (not hasattr(dev,'close_scratch') or dev.close_scratch.data.ptr+n*5600!=dev.info.data.ptr or
                    dev.info.nbytes!=dev.width*81000*4 or dev.close_scratch.data.ptr%8):
                raise ValueError('Not a shared-scratch test device')
            scratch=dev.close_scratch[:-dev.info.size]
        for key,x in allocate_daily(cp,n,scratch).items():
            setattr(self,key,x)
        self.initial_price = cp.empty_like(self.ask)
        self.initial_stock = cp.empty_like(self.made)
        self.totals = cp.empty((money.SHARDS,len(money.DAILY),100),cp.float64)
        self.seen = cp.empty((100,100),I)
        self.next = dev.cycle+1
        self.previous = None
        self.days = []
        self.labels = []
        self.bound = None
        self.start_recording(module,stream.chunk,stream)
        if shadow is None:
            self.trace = dev.trace if slips else cp.empty((dev.width,money.TAPE,13),cp.float64)
            self.tickets = dev.tickets if slips else cp.empty((dev.width,money.TAPE),I)
            self.attach(dev)
        else:
            self.bound = dev
            self.trace = shadow.trace
            self.tickets = shadow.tickets

    def after(self, grid, args):
        # The shadow receives the original audit tape in the same stream.
        d = self.bound
        self.count_legs(grid,(128,), (d.p,I(money.TAPE),args[25],args[4],d.idle,self.trace,
            self.ask,d.pages.finished,d.links,d.back,self.cash,self.flags,self.first,self.totals,
            self.seen,self.ledger,self.keys,self.sent,self.got,np.uint64(0),self.fault,self.pair_goods))
        self.receive(grid,args)

    def close_window(self):
        raise RuntimeError('Use the explicit tiled close, never the original table')


def close_book(book, module, tile, ref=None, expected=None, *, baskets=False):
    if len(book.days)!=money.WINDOW or len(book.labels)!=money.WINDOW or book.stream.sent:
        raise ValueError('Expected exactly one unused completed window')
    cp = book.cp
    t = perf_counter()
    totals = np.zeros((2,len(money.ROUTE),100))
    coverage = np.zeros(2,np.int64)
    positions = np.zeros((8,2))
    peak = 0
    used = 0
    for lo in range(0,book.n,tile.size):
        hi = min(book.n,lo+tile.size)
        v = tile.visit(book.n,lo,hi-lo,book.out,0,stream=book.stream.feed(lo//tile.size))
        tile.finish((money.SHARDS,),(128,),(I(hi-lo),I(money.WINDOW),v,book.initial_stock[lo:hi],
                     book.made[lo:hi],book.initial_price[lo:hi],tile.out,tile.fault))
        totals += tile.out.get().sum(axis=0)
        coverage += tile.counts.get()
        rt.verify_fault(tile.fault)
        occupied = int(cp.count_nonzero(tile.keys).get())
        peak = max(occupied,peak)
        used += occupied
        if ref is not None:
            actual = v.get()
            want = cp.ascontiguousarray(ref.ledger[:,lo:hi]).get()
            for i,k in enumerate(rt.LEDGER):
                positions[i] = np.maximum(positions[i],rt.equality(k,actual[i],want[i]))
    if (list(coverage)!=[book.labels[-1]]*2 or (ref is not None and used!=ref.used)
            or not book.labels[-1]<=book.stream.sent<=2*book.labels[-1]):
        raise AssertionError('Receipt coverage')
    routes = dict(zip(rt.ROUTES,totals.reshape(-1,100),strict=True))
    money.check_fields(routes)
    series = {k:np.stack([f[k] for f in book.days]) for k in book.days[0]}
    if not np.allclose(routes['issued'],series['turnover'].sum(0),rtol=3.e-10,atol=1.e-7):
        raise AssertionError('Route issues')
    errors = None
    if expected is not None:
        lag = {'lagged_consumption'} if book.lag is not None else set()
        if set(expected) != set(series)|set(routes)|{'opening_cost','cycle'}|lag:
            raise AssertionError('Daily schema')
        if lag and not np.array_equal(expected['lagged_consumption'],book.lag):
            raise AssertionError('Changed previous demand')
        if not np.array_equal(expected['cycle'],np.arange(book.next-money.WINDOW,book.next)):
            raise AssertionError('Wrong days')
        if not np.array_equal(expected['opening_cost'],book.quote):
            raise AssertionError('Changed opening quote')
        errors = dict(positions=positions.max(axis=0).tolist(),
                      daily={k:rt.equality(k,v,expected[k]) for k,v in series.items()},
                      routes={k:rt.equality(k,v,expected[k]) for k,v in routes.items()})
    result = dict(close=perf_counter()-t, used=used, peak=peak, sides=coverage.tolist(),
                calls=book.stream.sent, transfers=len(book.stream.bounds), high_water=book.peak,
                offload=book.flush_seconds, errors=errors,
                issued=float(routes['issued'].sum()),medium=float(routes['medium'].sum()))
    if baskets:
        # Value both the direct leg and the route denominator before the first
        # trade of the window. Never infer welfare from raw agreement counts.
        from scripts.gpu_basket_mix import window
        result['baskets'] = window(series, routes, book.quote)
    return result


def one(cp,codec,kernels,parts,args,method,*,copies=1,width=512,emit=None,
        trial=None, reuse=False):
    probe.clear(cp)
    module, slim = parts
    if copies == 1:
        e,dev = codec.restore(args.checkpoint,kernels)
        fixture = None
    else:
        from scripts import gpu_lift_fixture
        e,dev,fixture = gpu_lift_fixture.prepare(cp,kernels,codec,args.checkpoint,copies)
    probe.resize(dev,width)
    n = int(dev.p)
    pool = cp.get_default_memory_pool()
    extra = pool.used_bytes()
    if trial is not None:
        trial.bind(dev)
    before = pool.used_bytes()
    ref = money.MoneyBook(dev) if method in ('check','full') else None
    if method in ('host','check'):
        stream = rt.HostReceipts(cp,module,n,args.tile,n*1600,args.chunk)
        if emit is not None:
            from scripts.gpu_cash_tickets import Emitter
            book = Emitter(dev,module,emit,stream,shadow=ref)
        else:
            book = Compact(dev,module,slim,stream,shadow=ref)
        tile = rt.Tile(cp,module,args.tile,scratch=dev.info if reuse else None)
    else:
        book = None
    if method=='check':
        def both(grid,block,args):
            ref.capture(grid,block,args)
            book.after(grid,args)
        dev.fun.inventory = book.capture if emit is not None else both
    result = dict(arm=method, device_observer=pool.used_bytes()-before, before=before,
                  days=[], settled=0)
    if fixture is not None:
        result['fixture'] = fixture
        result['width'] = width
    if emit is not None and book is not None:
        result['emitter'] = emit[2]
        result['reader'] = emit[3]
    if trial is not None:
        result['trial'] = trial.arm
        result['packet'] = trial.kernels.sha256
        result['trial_bytes'] = before-extra
    if reuse:
        result['reuse'] = rt.shape(n,args.tile,1)['ledger']
    try:
        cp.cuda.get_current_stream().synchronize()
        start = perf_counter()
        for _ in range(money.WINDOW):
            if ref:
                ref.begin(e)
            if book:
                book.begin(e)
            snap, info = dev.step(e,full=False)
            row = dev.readout.record(e,snap)
            if (info['layout']['mean_friends'] != 100 or not np.isfinite(e.state.stock).all()
                    or e.state.stock.min()<0 or info['accepted']!=info['consumption']+info['inventory']):
                raise ValueError('Invalid day')
            result['settled'] += int(info['accepted'])
            if ref:
                ref.end(e,row,info)
            if book:
                book.end(e,row,info)
                book.verify_count(result['settled'])
            result['days'].append(dict(cycle=e.cycle,trades=int(info['accepted']),
                                       schedule=hashlib.sha256(dev.ordered).hexdigest(),
                                       mean=float(row['living_standard_mean'])))
            if fixture is not None:
                result['days'][-1].update(contacts=info['layout']['mean_friends'],
                                          groups=info['layout']['groups'],stale=info['stale'],
                                          pool_used=pool.used_bytes(), pool_allocated=pool.total_bytes())
        result['through_days'] = perf_counter()-start
        expected = ref.close_window() if ref else None
        if book:
            if trial is not None and trial.audit:
                if (trial.checked!=[n*money.WINDOW]*2 or trial.pending is not None
                        or trial.checked_groups[0]!=trial.checked_groups[1]
                        or trial.schedule.checks!=money.WINDOW):
                    raise ValueError('Incomplete joint verification')
                result.update(checked=trial.checked,calendars=trial.schedule.checks)
            result.update(close_book(book,module,tile,ref,expected))
        else:
            result.update(used=ref.used,issued=float(expected['issued'].sum()),
                          medium=float(expected['medium'].sum()))
        cp.cuda.get_current_stream().synchronize()
        result['elapsed'] = perf_counter()-start
        return result
    finally:
        if ref:
            ref.detach()
        else:
            book.detach()
        if trial is not None:
            trial.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--tile',type=int,default=2000)
    parser.add_argument('--chunk',type=int,default=524288)
    parser.add_argument('--pairs',type=int,default=0,help='Short timed comparisons after the check')
    parser.add_argument('--tickets',action='store_true',help='Test private accepted ticket emitter')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if (args.out.exists() or not 1<=args.pairs+1<=5 or not 256<=args.tile<=4096
            or not 65536<=args.chunk<=2097152):
        parser.error('Choose unused output, 0-4 pairs, limited tile and buffer')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        meta = tower.read(args.checkpoint/'manifest.json')
        n = meta['config']['population']
        if n>20000 or meta['pages']!=8:
            raise ValueError('Use a 10k or 20k day boundary')
        host = tower.memory_windows()
        if host and min(host.values()) < 4_000_000_000+n*(47_500+1600*rt.RECEIPT):
            raise MemoryError('Low available RAM')
        free = int(cp.cuda.runtime.memGetInfo()[0])
        shape = rt.shape(n,args.tile,n*1600)
        reserved = (probe.preflight(meta,free,512,True)+shape['ledger']+args.tile*6400+
                    args.chunk*64+n*100*120+64_000_000)
        if args.tickets:
            reserved += 512*money.TAPE*4
        if reserved*1.1 + 1_000_000_000 > free:
            raise MemoryError('Need space for both books')
        kernels = day.Kernels(cp,8,True,True)
        if kernels.sha256 != BASE:
            raise ValueError('Unknown simulator')
        codec = resident.Archive(cp)
        module, digest = rt.compile_ledger(cp)
        src = daily_only(money.SOURCE.read_text(encoding='utf-8'))
        slim = day.precise(cp,src)
        check = rt.edges(cp,module)
        emit = None
        if args.tickets:
            from scripts import gpu_cash_tickets
            emit = gpu_cash_tickets.compile_all(cp)
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        result = dict(scope=__doc__,schema=1, gpu=props['name'].decode(), priority=tower.priority(),
                      script=tower.digest(Path(__file__)), helper=tower.digest(Path(rt.__file__)),
                      source=hashlib.sha256(src.encode()).hexdigest(), recorder=digest, observer=OBSERVER,
                      kernel=kernels.sha256, n=n, checkpoint=meta['sha256'], through=meta['cycle'],
                      seed=meta['config']['seed'], width=512, tile=args.tile, chunk=args.chunk,
                      free=free, reserved=reserved, checks=check, windows=[])
        order = ['check']
        for i in range(args.pairs):
            order.extend(('host','full') if i%2 else ('full','host'))
        for method in order:
            w = one(cp,codec,kernels,(module,slim),args,method,emit=emit)
            if result['windows'] and w['days'][0]['schedule']!=result['windows'][0]['days'][0]['schedule']:
                raise ValueError('Different opening schedules')
            result['windows'].append(w)
            print(method,w['device_observer'],w['settled'],round(w['elapsed'],4),flush=True)
        tower.save(args.out,result)


if __name__ == '__main__':
    main()
