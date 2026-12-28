"""Audit one G60 window twice, using the same tape and no new economic rules.

Only aggregate errors/timings leave the process. The original book and raw
positions stay alive for comparison and ARE part of the validation memory.
This does not run a million-person economy or change any G60 limit.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import gpu_width_probe as probe
from scripts.parallel_lab import day, money_flow as money, resident, tower

SRC = Path(__file__).with_suffix('.cu')
I, U = np.int32, np.uint32
ITEM = 1 << 20
RECEIPT = 32
LEDGER = ('own_out','inv_out','own_got','inv_got','my_fee','their_fee','party','item')
ROUTES = tuple(k+s for s in ('','_private') for k in money.ROUTE)


def shape(n, tile, trades):
    if not 1 <= tile <= min(100_000, n) or n > 1_000_000 or not 1 <= trades < 2**31:
        raise ValueError('Unsafe tile or count')
    cap = 1 << (10_000*tile-1).bit_length()
    if cap >= 2**31:
        raise ValueError('Return ledger too wide')
    return dict(people=n, tile=tile, tiles=(n+tile-1)//tile,
                slots=cap, ledger=cap*24+tile*100*8*8, receipts=trades*RECEIPT,
                capture_limit=trades)


def compile_ledger(cp):
    source = money.SOURCE.read_text(encoding='utf-8')
    data = source+'\n'+SRC.read_text(encoding='utf-8')
    return day.precise(cp, data), hashlib.sha256(data.encode()).hexdigest()


def verify_fault(fault):
    code = int(fault.get()[0])
    if code:
        raise RuntimeError(f'Reject tiled route experiment: fault {code}')


class Recording(money.MoneyBook):
    def __init__(self, dev, module, capacity, stream=None):
        super().__init__(dev)
        self.start_recording(module,capacity,stream)

    def start_recording(self, module, capacity, stream):
        cp = self.cp
        self.capacity = capacity
        self.out = cp.empty((capacity,4), cp.uint64)
        self.head = cp.zeros(1, cp.uint32)
        self.recording_fault = cp.zeros(1, I)
        self.keep = module.get_function('keep_trades')
        self.labels = []
        self.stream = stream
        self.turns = 0
        self.peak = 0
        self.flush_seconds = 0.

    def capture(self, grid, block, args):
        super().capture(grid, block, args)
        self.receive(grid,args)

    def receive(self, grid, args):
        dev = self.bound
        self.keep(grid,(128,),(dev.p, I(money.TAPE), args[25],args[4],dev.idle,self.trace,
                              self.out, self.head, U(self.capacity), self.recording_fault))
        if self.stream is not None:
            self.turns += int(grid[0])
            if self.turns >= self.capacity//128:
                self.flush()

    def flush(self):
        verify_fault(self.recording_fault)
        used = int(self.head.get()[0])
        if not 0 <= used <= self.capacity:
            raise AssertionError('Receipt overflow')
        self.peak = max(used,self.peak)
        if used:
            start = perf_counter()
            self.stream.save(self.out[:used])
            self.head.fill(0)
            self.flush_seconds += perf_counter()-start
        self.turns = 0

    def verify_count(self, accepted):
        verify_fault(self.recording_fault)
        if self.stream is not None:
            self.flush()
        observed = self.stream.pos if self.stream is not None else int(self.head.get()[0])
        if observed != accepted:
            raise AssertionError('Receipt count does not equal settlement count')
        self.labels.append(accepted)


def equality(label, observed, expected):
    if (observed.shape != expected.shape or not np.isfinite(observed).all()
            or np.any(observed<0) or not np.isfinite(expected).all() or np.any(expected<0)):
        raise ValueError(f'Bad numerical data: {label}')
    err = np.abs(observed-expected)
    normal = err / (2.e-6+3.e-10*np.abs(expected))
    if normal.max() > 1.:
        raise AssertionError(f'Changed measurement: {label} {normal.max()}')
    return float(err.max()),float(normal.max())


def index_tape(cp, module, n, size, tape, length):
    """Two passes over the tags. A tile has <=length refs even at full overlap."""
    blocks = (n+size-1)//size
    if not (0 < length < 2**31 and length <= len(tape) and tape.shape == (len(tape),4)
            and tape.dtype == cp.uint64 and tape.flags.c_contiguous):
        raise ValueError('Bad receipt buffer')
    count = cp.zeros(blocks, U)
    fault = cp.zeros(1,I)
    run = module.get_function('refs')
    grid = ((length+255)//256,)
    base = (I(n),I(size),I(length),tape)
    run(grid,(256,),base+(count,count,fault,I(0),fault))
    verify_fault(fault)
    ends = np.cumsum(count.get(),dtype=np.uint64)
    if not length <= int(ends[-1]) <= 2*length:
        raise ValueError('Invalid number of references')
    endpoint = cp.asarray(ends,dtype=U)
    out = cp.empty(int(ends[-1]),I)
    start = np.r_[0,ends[:-1].astype(np.int64)].astype(U)
    cursor = cp.asarray(start)
    run(grid,(256,),base+(cursor,endpoint,out,I(1),fault))
    verify_fault(fault)
    if not np.array_equal(cursor.get(),ends):
        raise ValueError('Failed to fill index')
    return [out[int(a):int(b)] for a,b in zip(start,ends,strict=True)]


def pairs(size, chunks):
    """Row i is contiguous in the packed lower triangle. Each later
    row contributes exactly one extra bin. No double-counted diagonal."""
    left = size*(size+1)//2
    yield left, left+size+1
    for j in range(size+1,chunks):
        offset = j*(j+1)//2 + size
        yield offset, offset+1


class HostReceipts:
    """One host copy, plus a bounded scratch chunk and compact offsets."""
    def __init__(self, cp, module, n, size, length, chunk, *, on_demand=False):
        self.cp = cp
        self.n, self.size = n, size
        self.tiles = (n+size-1)//size
        self.bins = self.tiles*(self.tiles+1)//2
        if not (1 <= self.tiles <= 1024 and 1 <= length < 2**31 and 1 <= chunk <= 4_194_304):
            raise ValueError('Unsafe split layout')
        self.chunk = min(chunk,length)
        groups = (length+self.chunk-1)//self.chunk
        if groups*(self.bins+1)*4 > 1_000_000_000:
            raise ValueError('Too many pair offsets for this experiment')
        self.hist = cp.empty(self.bins,U)
        self.ends = cp.empty_like(self.hist)
        self.fault = cp.zeros(1,I)
        self.run = module.get_function('split_pairs')
        self.scratch = cp.empty((self.chunk,4),cp.uint64)
        self.ceiling = length
        self.host = None if on_demand else np.empty((length,4),np.uint64)
        self.bounds = []
        self.pos = 0
        self.sent = 0

    def save(self, data):
        if (len(data)+self.pos>self.ceiling or data.shape!=(len(data),4) or data.dtype!=np.uint64
                or not data.flags.c_contiguous):
            raise ValueError('Wrong receipt tape')
        for pos in range(0,len(data),self.chunk):
            if (len(self.bounds)+1)*(self.bins+1)*4 > 1_000_000_000:
                raise MemoryError('Too many pair offsets for this experiment')
            part = data[pos:pos+self.chunk]
            grid = ((len(part)+255)//256,)
            base = (I(self.n),I(self.size),I(len(part)),part,self.hist,self.ends,self.scratch)
            self.hist.fill(0)
            self.run(grid,(256,),base+(I(0),self.fault))
            verify_fault(self.fault)
            offsets = np.zeros(self.bins+1,U)
            np.cumsum(self.hist.get(),dtype=U,out=offsets[1:])
            if int(offsets[-1])!=len(part):
                raise AssertionError('Incomplete pair accounting')
            self.ends.set(offsets[1:])
            self.hist.set(offsets[:-1])
            self.run(grid,(256,),base+(I(1),self.fault))
            verify_fault(self.fault)
            if not np.array_equal(self.hist.get(),offsets[1:]):
                raise AssertionError('Unfilled pair buckets')
            base,chunk=self.download(len(part))
            self.bounds.append((base,offsets,chunk))
            self.pos += len(part)

    def download(self,count):
        if self.host is None:
            # One physical allocation per actual flush. Keep a single
            # backing store per receipt, even across owner partitions.
            base,chunk = 0,np.empty((count,4),np.uint64)
        else:
            base,chunk = self.pos,self.host
        self.scratch[:count].get(out=chunk[base:base+count])
        return base,chunk

    def feed(self, idx):
        # At most one occurrence per receipt in this tile, even if both
        # counterparties are in it. Reuse the same staging slab each time.
        ranges = list(pairs(idx,self.tiles))
        buf = np.empty((self.chunk,4),np.uint64)
        take = 0
        for pos,offsets,chunk in self.bounds:
            for i,j in ranges:
                start, end = pos+int(offsets[i]),pos+int(offsets[j])
                while start < end:
                    copy = min(self.chunk-take,end-start)
                    buf[take:take+copy] = chunk[start:start+copy]
                    start += copy
                    take += copy
                    if take==self.chunk:
                        self.scratch.set(buf)
                        self.sent += take
                        yield self.scratch
                        take = 0
        if take:
            self.scratch[:take].set(buf[:take])
            self.sent += take
            yield self.scratch[:take]


class Tile:
    def __init__(self, cp, module, size, *, scratch=None):
        self.cp = cp
        self.size = size
        self.cap = shape(size, size, 1)['slots']
        if scratch is None:
            self.keys = cp.empty(self.cap, cp.uint64)
            self.sent = cp.empty(self.cap, cp.float64)
            self.got = cp.empty(self.cap, cp.float64)
            self.v = cp.empty((8,size,100), cp.float64)
        else:
            if (scratch.dtype!=cp.float32 or not scratch.flags.c_contiguous
                    or scratch.nbytes<shape(size,size,1)['ledger'] or scratch.data.ptr%8):
                raise ValueError('Unsafe post-window scratch slab')
            # Only AFTER all settlements and the final daily readout.
            base = scratch.ravel().view(cp.float64)
            self.keys = base[:self.cap].view(cp.uint64)
            self.sent = base[self.cap:2*self.cap]
            self.got = base[2*self.cap:3*self.cap]
            self.v = base[3*self.cap:3*self.cap+800*size].reshape(8,size,100)
        self.fault = cp.zeros(1,I)
        self.counts = cp.zeros(2, cp.uint32)
        self.out = cp.zeros((money.SHARDS,2,len(money.ROUTE),100), cp.float64)
        self.run = module.get_function('account')
        self.remainder = module.get_function('account_returns')
        self.finish = module.get_function('finish_routes')

    def visit(self, n, start, count, tape, length, refs=None, stream=None):
        if not (1 <= count <= self.size and 0 <= start <= n-count and 1 <= n <= 1_000_000
                and 0 <= length <= len(tape) and length < 2**31
                and tape.dtype == np.uint64 and tape.shape == (len(tape),4) and tape.flags.c_contiguous):
            raise ValueError('Invalid tile or tape dimensions')
        if refs is not None and not (refs.ndim==1 and refs.dtype==I and refs.flags.c_contiguous
                                     and len(refs)<=length):
            raise ValueError('Bad accounting references')
        v = self.v.ravel()[:8*count*100].reshape(8,count,100)
        for a in (self.keys,self.sent,self.got,self.counts,v):
            a.fill(0)
        if stream is not None and refs is not None:
            raise ValueError('Choose one source')
        batches = (tape[:length],) if stream is None else stream
        for part in batches:
            take = len(part) if refs is None else len(refs)
            if not take:
                continue
            self.run(((take+255)//256,),(256,),(I(n),I(start),I(count),I(take),part,
                     self.keys,self.sent,self.got,np.uint64(self.cap-1),v,self.fault,self.counts,
                     self.fault if refs is None else refs,I(len(part)),I(refs is not None)))
        self.remainder(((self.cap+255)//256,), (256,), (I(self.cap),I(count*100),self.keys,
                                                      self.sent,self.got,v))
        return v


def compare(book, reference, module, size, span, method, chunk):
    cp = book.cp
    n = book.n
    length = book.labels[-1]
    result = shape(n, size, length)
    tile = Tile(cp, module, size)
    totals = np.zeros((2,len(money.ROUTE),100))
    coverage = np.zeros(2, np.int64)
    max_err = np.zeros((8,2))
    filled = 0
    peak = 0
    seconds = 0.
    cp.cuda.get_current_stream().synchronize()
    build = 0.
    links = 0
    indexed = method=='index'
    host = None
    if indexed:
        t = perf_counter()
        refs = index_tape(cp,module,n,size,book.out,length)
        links = sum(map(len,refs))
        build = perf_counter()-t
    if method=='host':
        t = perf_counter()
        host = HostReceipts(cp,module,n,size,length,chunk)
        host.save(book.out[:length])
        build = perf_counter()-t
    if method=='stream':
        host = book.stream
        if host is None or host.size!=size or host.pos!=length:
            raise ValueError('Wrong live recording')
        build = book.flush_seconds
    for lo in range(0,n,size):
        hi = min(n,lo+size)
        t = perf_counter()
        v = tile.visit(n,lo,hi-lo,book.out,0 if host else length,refs[lo//size] if indexed else None,
                       host.feed(lo//size) if host else None)
        tile.finish((money.SHARDS,), (128,), (I(hi-lo),I(span),v,book.initial_stock[lo:hi],
                     book.made[lo:hi],book.initial_price[lo:hi],tile.out,tile.fault))
        totals += tile.out.get().sum(axis=0)
        coverage += tile.counts.get()
        verify_fault(tile.fault)
        seconds += perf_counter()-t
        used = int(cp.count_nonzero(tile.keys).get())
        peak = max(peak, used)
        filled += used
        actual = v.get()
        expected = cp.ascontiguousarray(book.ledger[:,lo:hi]).get()
        for i,k in enumerate(LEDGER):
            max_err[i] = np.maximum(max_err[i], equality(k, actual[i], expected[i]))
    if list(coverage) != [length,length] or filled != book.used:
        raise AssertionError('Mismatched trade or key coverage')
    errors = {key: equality(key,x,reference[key]) for key,x in zip(ROUTES,totals.reshape(-1,100),strict=True)}
    visits = host.sent if host else (links if indexed else length*result['tiles'])
    if host and not length<=visits<=2*length:
        raise AssertionError('Invalid host coverage')
    return dict(result, sides=coverage.tolist(), seconds=seconds+build, fields=8*n*100,
                method=method, links=links, build=build, visits=visits,
                host_bytes=(host.host.nbytes+len(host.bounds)*(host.bins+1)*4+host.chunk*32) if host else 0,
                batches=len(host.bounds) if host else 0,
                peak_capture=book.peak if method=='stream' else length,
                capture_bytes=(book.capacity*32+host.scratch.nbytes) if host else book.capacity*32+links*4,
                transferred=(visits+length)*32 if host else 0,
                used=filled, peak=peak,
                ledger_error=dict(zip(LEDGER,max_err.tolist(),strict=True)), route_error=errors)


def fixture():
    # Separate launches, as if days 1 & 10. Large ids must be peers, not
    # goods. The payer in a consumption transaction gets no stock credit.
    return [[(1,7,131079,99,0,4.,1.,.5,.5), (1,131072,131071,42,99,2.,2.,.75,1.),
             (1,999999,7,0,99,1.,2.,.75,1.), (1,7,999999,7,0,2.,1.,1.,.5)],
            [(1,131079,7,99,0,2.,1.,1.,.5), (0,131071,131072,42,99,2.,2.,.5,.75),
             (0,7,999999,0,99,4.,1.,.75,.5), (1,7,131071,0,42,1.,1.,.5,1.),
             (1,7,131072,42,99,5.,1.,.75,1.)]]


def slow_ledger(days):
    people = {i: np.zeros((8,100)) for day_rows in days for r in day_rows for i in r[1:3]}
    sides = {}

    def add(a, x, b, y, qty, send):
        for kind,other in ((6,b),(7,y)):
            sides.setdefault((a,x,kind,other),[0.,0.])[int(send)] += qty

    for rows in days:
        for stock,a,b,x,y,q,rate,tx,ty in rows:
            z = q*rate
            debit, give = z/max(ty,float(np.float32(1.e-6))), q/max(tx,float(np.float32(1.e-6)))
            people[a][0,y] += debit
            people[a][4,y] += debit-z
            add(a,y,b,x,debit,True)
            if stock:
                people[a][2,x] += q
                add(a,x,b,y,q,False)
            people[b][1,x] += give
            people[b][3,y] += z
            people[b][5,x] += give-q
            add(b,x,a,y,give,True)
            add(b,y,a,x,z,False)
    for (a,x,kind,_), amounts in sides.items():
        people[a][kind,x] += min(amounts)
    return people, len(sides)


def edges(cp, module):
    keep = module.get_function('keep_trades')
    n = 1_000_000
    days = fixture()
    length = sum(map(len,days))
    tape = cp.empty((length,4), cp.uint64)
    head = cp.zeros(1, U)
    fault = cp.zeros(1, I)

    def store(rows, capacity):
        for stage in (0,1):
            src = [r for r in rows if r[0]==stage]
            if not src:
                continue
            records = np.zeros((len(src),2,13), dtype=np.float64)
            for i,(_,a,b,x,y,q,rate,tx,ty) in enumerate(src):
                records[i,0] = [a,1. if stage else 2.,b,x,3,y,0,0,0,q,rate,tx,ty]
            records[:,1,6] = 4  # rejected rows are not receipts
            keep((len(src),), (128,), (I(n),I(2),I(stage),cp.asarray(records[:,0,0], I),
                   cp.full(len(src),2,I),cp.asarray(records),tape,head,U(capacity),fault))

    for rows in days:
        store(rows,length)
    verify_fault(fault)
    if int(head.get()[0]) != length:
        raise AssertionError('Accepted and rejected rows mixed')
    expected, keys = slow_ledger(days)
    tile = Tile(cp,module,2)
    seen = 0
    sides = np.zeros(2,np.int64)
    for a in sorted(expected):
        value = tile.visit(n,a,1,tape,length)
        verify_fault(tile.fault)
        seen += int(cp.count_nonzero(tile.keys).get())
        sides += tile.counts.get()
        np.testing.assert_allclose(value.get()[:,0],expected[a],rtol=1.e-14,atol=1.e-14)
    if keys != seen or list(sides) != [length,length]:
        raise AssertionError('Edge receipts conflated')
    width = 4095  # 131071 and 131072 fall in the same tile
    refs = index_tape(cp,module,n,width,tape,length)
    spill = HostReceipts(cp,module,n,width,length,3)
    spill.save(tape)
    lazy = HostReceipts(cp,module,n,width,length+100,3,on_demand=True)
    lazy.save(tape)
    if lazy.pos!=length or sum(a.nbytes for _,_,a in lazy.bounds)!=length*RECEIPT:
        raise AssertionError('Receipt chunks must grow only with accepted trades')
    if sum(map(len,refs)) != sum(1+int(a//width!=b//width) for d in days for _,a,b,*_ in d):
        raise AssertionError('Should use one reference when both parties belong to one tile')
    for j in range(len(refs)):
        if len(refs[j]):
            selected = sorted(int(k) for k in refs[j].get())
            required = [i for i,r in enumerate(tape.get()[:,0]) if
                        j in ((int(r) % ITEM)//width, ((int(r)>>20) % ITEM)//width)]
            if selected != required:
                raise AssertionError('Bad receipt ids')
            read = np.concatenate([r.get() for r in spill.feed(j)])
            want = tape.get()[required]
            if sorted(map(tuple,read)) != sorted(map(tuple,want)):
                raise AssertionError('Host transfer changed receipts')
            dynamic = np.concatenate([r.get() for r in lazy.feed(j)])
            if sorted(map(tuple,dynamic)) != sorted(map(tuple,want)):
                raise AssertionError('Lazy receipt chunks differ')
    store(days[0],length)
    if int(fault.get()[0]) != 12:
        raise AssertionError('Receipt overflow did not stop calculation')
    head.fill(0)
    fault.fill(0)
    store([(1,7,131072,99,0,1.,1.,.7,.5)],length)
    if int(fault.get()[0]) != 11 or int(head.get()[0]):
        raise AssertionError('Narrowed a non-float32 factor')
    return dict(highest=max(expected), people=len(expected), trades=length, distinct=keys,
                overflow_rejected=True, narrowing_rejected=True)


def experiment(cp, args):
    path = args.checkpoint
    meta = tower.read(path/'manifest.json')
    n = meta['config']['population']
    if n > 20_000 or meta['pages'] != 8:
        raise ValueError('This is a small validation, not a population test')
    free = int(cp.cuda.runtime.memGetInfo()[0])
    capacity = n*1600
    peak = shape(n, max(args.tiles), capacity)
    extra = args.chunk*64 if args.stream else peak['receipts']+max(capacity*8,args.chunk*32)
    reserved = probe.preflight(meta,free,512,True)+peak['ledger']+8*8*100*peak['tile']+extra
    if reserved*1.1 + 1_000_000_000 > free:
        raise MemoryError('Not enough space for both books and receipts')
    host = tower.memory_windows()
    if host and min(host.values()) < 4_000_000_000 + n*47_500 + capacity*32:
        raise MemoryError('Insufficient memory for the host copy')
    kernels = day.Kernels(cp,8,True,True)
    module, digest = compile_ledger(cp)
    check = edges(cp,module)
    probe.clear(cp)
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    e,dev = resident.Archive(cp).restore(path,kernels)
    stream = HostReceipts(cp,module,n,args.tiles[0],capacity,args.chunk) if args.stream else None
    book = Recording(dev,module,args.chunk if stream else capacity,stream)
    accepted = 0
    try:
        cp.cuda.get_current_stream().synchronize()
        start = perf_counter()
        for _ in range(money.WINDOW):
            book.begin(e)
            snap, info = dev.step(e,full=False)
            row = dev.readout.record(e,snap)
            book.end(e,row,info)
            if (info['layout']['mean_friends'] != 100 or not np.isfinite(e.state.stock).all()
                    or e.state.stock.min() < 0 or info['accepted'] != info['consumption'] + info['inventory']):
                raise ValueError('Invalid day')
            accepted += int(info['accepted'])
            book.verify_count(accepted)
        reference = book.close_window()
        elapsed = perf_counter()-start
    finally:
        book.detach()
    panels = []
    for i,size in enumerate(args.tiles):
        modes = ['stream'] if args.stream else ['scan','index','host']
        j = i%3
        group = []
        for method in modes[j:]+modes[:j]:
            probe.clear(cp)
            arm = compare(book,reference,module,size,money.WINDOW,method,args.chunk)
            panels.append(arm)
            if method!='scan':
                group.append(arm['visits'])
            print('tile',size,method,'peak',arm['peak'],'seconds',round(arm['seconds'],4),flush=True)
        if len(set(group)) != 1:
            raise AssertionError('Host and GPU indices disagree on receipt count')
    return dict(schema=4,scope=__doc__, script=tower.digest(Path(__file__)), chunk=args.chunk,
                through=meta['cycle'], seed=meta['config']['seed'], checkpoint=meta['sha256'],
                kernel=kernels.sha256, observer=book.sha, recorder=digest, gpu=props['name'].decode(),
                priority=tower.priority(), free=free, reserved=reserved, n=n, width=512,
                days=money.WINDOW, capacity=capacity, settled=book.labels, controls=check,
                slots=book.size, occupied=book.used, reference_and_recording=elapsed,
                comparisons=panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--tiles',type=int,nargs='+',default=[2048,1000])
    parser.add_argument('--chunk',type=int,default=524288)
    parser.add_argument('--stream',action='store_true',help='Offload receipts during the ten days')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if (args.out.exists() or not 1 <= len(args.tiles) <= 6 or min(args.tiles)<256
            or not 65536 <= args.chunk <= 4194304 or (args.stream and len(args.tiles)!=1)):
        parser.error('Choose an unused path and 1-6 bounded tiles of >=256')
    if os.name == 'nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        result = experiment(cp,args)
        tower.save(args.out,result)
        print('settled',result['settled'][-1],'keys',result['occupied'])


if __name__ == '__main__':
    main()
