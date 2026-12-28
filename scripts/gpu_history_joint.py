"""Short G60 experiment: direct archive, compact book, GPU calendar, reused
quotes and settlement-only receipts. No policy changes, checkpoint publication
or long trajectories. A larger connected fixture is not a real population."""
from __future__ import annotations

import argparse
from copy import copy
import ctypes
import os
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from scripts import gpu_calendar_dag as dag, gpu_cash_tickets as ticket, gpu_exchange as g
from scripts import gpu_history_frame as frame, gpu_history_short as hs, gpu_packet_probe as packet
from scripts import gpu_history_slip as slip
from scripts import gpu_history_start as opening
from scripts import gpu_route_live as live, gpu_route_tiles as rt, gpu_width_probe as probe, gpu_lift_fixture
from scripts.parallel_lab import day, money_flow as money, resident, tower


def layout(n,width,channels=12,chunk=2**20,*,shared=False,transit=False,guarded=False):
    """Illustrative allocation only. Includes a full worst reserved receipt count."""
    g.need(103<=n<=1_000_000 and 1536<=width<=4096 and 262144<=chunk<=4194304,
           'Not a supported load')
    forecast=frame.forecast(n,width,channels)
    capacity=width*81000*4+(5600*n if shared else 0)
    if shared:
        size=next(k for k in (25600,12800,6400,3200,1600)
                  if rt.shape(n,min(n,k),1)['ledger']<=capacity)
    else:
        size=3200 if width>=3072 else 1600
    size=min(n,size)
    shape=rt.shape(n,size,n*1600)
    bins=shape['tiles']*(shape['tiles']+1)//2
    g.need(shape['ledger']<=capacity and shape['tiles']<=1024,'Not enough empty packet space')
    # 7.6 kB/person of live daily arrays; budget extra temporary allocations
    # at the same 12 kB/person as in the paired receipt probe.
    extra=n*12000+64_000_000+width*40_000+chunk*64+dag.budget(n,100)
    if guarded:
        extra+=(ticket.guard_capacity(width,chunk)-chunk)*(rt.RECEIPT+4)
    if transit:
        g.need(slip.fits(n,size),'Bad transfer size')
        extra+=chunk*24+4
    projected=forecast['device']+extra
    max_bounds=((n*1600+chunk-1)//chunk)*(bins+1)*4
    return dict(**forecast,with_observer=projected,with_observer_free=1_000_000_000+(projected*11+9)//10,
                tile=size,chunk=chunk,bins=bins,ledger=shape['ledger'],tiles=shape['tiles'],
                receipt_ceiling=n*1600,host_ledger_max=n*1600*rt.RECEIPT,
                nominal_offset_bytes=max_bounds,offset_ceiling=1_000_000_000,
                host_arrays=4058*n+6000,host_mirror_old=23258*n+5600,
                preflight_ok_for_offsets=max_bounds<=1_000_000_000)


def sources(*,guarded=False):
    base=hs.program('compact')
    return (packet.variant(base,'joint'),hs.program('compact',ticket.emitter(guarded=guarded)),
            ticket.consume(guarded=guarded))


def combine(cp,*,guarded=False):
    a,b,c=sources(guarded=guarded)
    quote=day.precise(cp,a).get_function('packet')
    trace=day.precise(cp,b).get_function('inventory')
    return (quote,g.sha(a.encode())),(trace,day.precise(cp,c),g.sha(b.encode()),g.sha(c.encode()))


def preflight(cp,meta,width,chunk,audit,copies=1,*,shared=False,transit=False,guarded=False):
    n=g.integer(meta['config']['population']*copies,103,100_000)
    budget=layout(n,width,chunk=chunk,shared=shared,transit=transit,guarded=guarded)
    g.need(budget['preflight_ok_for_offsets'],'Directory preflight failed')
    free=int(cp.cuda.runtime.memGetInfo()[0])
    host=tower.memory_windows()
    # Existing guards remain mandatory. In particular very large scenarios
    # are not executable just because a projected steady state fits.
    if host and min(host.values())<4_000_000_000+n*(47_500+1600*rt.RECEIPT):
        raise MemoryError('Need more RAM or commit headroom')
    cost=budget['with_observer']
    if audit:
        cost+=money.extra_bytes(n,width)+width*(81000*4+10100*8)+n*100*64
    if cost*1.1+1_000_000_000>free:
        raise MemoryError('Not enough GPU space for simultaneous audit buffers')
    return budget


def expand(cp,base,codec,code,path,width,copies,meta,*,shared=False):
    from hashlib import sha256

    n=meta['config']['population']
    digests=[]
    def restore():
        e,dev=frame.load(cp,base,codec,code,path,width,12)
        digest=sha256()
        frame.export_history(dev,digest.update)
        digests.append(digest.hexdigest())
        return e,dev

    def history(dev):
        for i in range(copies):
            with (path/'body.bin').open('rb') as f:
                f.seek(meta['base_bytes'])
                reader=resident.Stream(f)
                counts,pages=frame.import_history(dev,reader,i*n,n)
                g.need(counts==meta['counts'] and pages==meta['recorded'] and
                       f.tell()==meta['bytes'] and reader.sha.hexdigest()==digests[0],
                       'Lifted history source differs')
            audit=sha256()
            frame.export_history(dev,audit.update,i*n,n)
            g.need(audit.hexdigest()==digests[0],'Incomplete directed history in copy')
        return copies*meta['counts']['cells']

    def allocate(e):
        return frame.FrameDay(cp,base,e,width,12,code,shared=shared)
    return gpu_lift_fixture.expand(cp,restore,copies,frame.partial,allocate,history)


def timed(cp,base,codec,code,path,module,quote,emit,width,chunk,audit,copies=1,*,shared=False,windows=1,
          transit=None,cold=None,guarded=False,group_limit=None,baskets=False):
    g.need(1<=windows<=2,'Short validation only')
    probe.clear(cp)
    if cold is not None:
        g.need(path is None and copies==1 and cold in (10000,20000,50000,100000),'Cold stress only')
        meta={'config':{'population':cold}}
    else:
        meta=tower.read(path/'manifest.json')
    budget=preflight(cp,meta,width,chunk,audit,copies,shared=shared,transit=transit is not None,
                     guarded=guarded)
    if cold is not None:
        e,dev=opening.cold(cp,base,code,cold,2161,width,shared)
        fixture=None
    elif copies>1:
        e,dev,fixture=expand(cp,base,codec,code,path,width,copies,meta,shared=shared)
    else:
        e,dev=frame.load(cp,base,codec,code,path,width,12,shared=shared)
        fixture=None
    records,_=run_windows(e,dev,module,quote,emit,budget,audit,shared,windows,transit,
                          guarded,group_limit,fixture,baskets=baskets)
    return records


def run_windows(e,dev,module,quote,emit,budget,audit,shared,windows,transit,
                guarded,group_limit=None,fixture=None,previous=None,*,observer=None,baskets=False):
    cp,width,chunk=dev.cp,dev.width,budget['chunk']
    n=int(dev.p)
    if observer is not None:
        g.need(audit and transit is None,'Receipt replay requires the original audited tape')
    g.need(1<=windows<=2 and n==budget['n'] and width==budget['width'] and
           dev.pages.folds==0,'Fresh window boundary required')
    pool=cp.get_default_memory_pool()
    pool.free_all_blocks()
    initial=pool.used_bytes()
    variant=copy(dev.fun)
    variant.packet,variant.sha256=quote
    trial=packet.Packet('joint',dict(joint=variant),audit)
    trial.bind(dev)
    ref=money.MoneyBook(dev) if audit else None
    size=budget['tile']
    opts=(cp,module,n,size,budget['receipt_ceiling'],chunk)
    stream=rt.HostReceipts(*opts,on_demand=True) if transit is None else slip.Transit(*opts,transit)
    book=ticket.Emitter(dev,module,emit,stream,shadow=ref,shared=shared,guarded=guarded)
    if previous is not None:
        g.need(previous.shape==(100,) and np.isfinite(previous).all() and previous.min()>=0,
               'Invalid consumption lag')
        book.previous=previous.copy()
        if ref:
            ref.previous=previous.copy()
    tile=rt.Tile(cp,module,size,scratch=dev.close_scratch if shared else dev.info)
    if audit:
        dev.fun.inventory=book.capture
    if group_limit is not None:
        # Only the daily group builder sees the smaller limit. Keep the
        # physical layout, tile size, and guard identical for all variants.
        g.need(not audit and 512<=group_limit<=width,'Invalid calendar limit')
        draw=dev.schedule
        def fixed_storage(engine):
            dev.width=group_limit
            try:
                order,lengths,stats=draw(engine)
            finally:
                dev.width=width
            g.need(int(lengths.max())<=group_limit,'Group overflow')
            return order,lengths,stats
        dev.schedule=fixed_storage
    records=[]
    try:
        for i in range(windows):
            record=measure(module,e,dev,budget,pool,trial,ref,book,tile,shared,i*money.WINDOW,
                           observer=observer if i+1==windows else None,baskets=baskets)
            if i==0 and previous is not None:
                g.need(np.array_equal(book.lag,previous),'Missing consumption lag on restart')
                record['lag_hash']=g.sha(book.lag)
            record.update(gpu_before=initial,shared=shared,sequence=i)
            if group_limit is not None:
                record['group_limit']=group_limit
            if fixture:
                record['fixture']=fixture
            records.append(record)
            if i+1<windows:
                # The next begin() overwrites ALL scratch arrays. Retain the
                # lagged consumption and do not reset the simulation clock.
                g.need(book.turns==0 and int(book.head.get()[0])==0,'Uncommitted receipts')
                stream.bounds.clear()
                stream.sent=stream.pos=0
                book.days.clear()
                book.labels.clear()
                book.peak=0
                book.flush_seconds=0.
        return records,book.previous.copy()
    finally:
        if ref:
            ref.detach()
        else:
            book.detach()
        trial.close()


class Events:
    """Time only the original dispatches in the same stream. Never wait per launch."""
    def __init__(self,dev,book):
        self.dev=dev
        self.original=book.emit
        self.rows=[]
        book.emit=self

    def __call__(self,grid,block,args):
        d=self.dev
        first=d.cp.cuda.Event()
        last=d.cp.cuda.Event()
        first.record(d.stream)
        self.original(grid,block,args)
        last.record(d.stream)
        self.rows.append((int(grid[0]),first,last))

    def summary(self):
        # Called after the mandatory day boundary, never inside a trade.
        n=int(self.dev.p)
        g.need(sum(r[0] for r in self.rows)==2*n,'Missing settlement events')
        times=[self.dev.cp.cuda.get_elapsed_time(a,b)*.001 for _,a,b in self.rows]
        return dict(dispatches=len(times),emission=sum(times),longest=max(times))


def measure(module,e,dev,budget,pool,trial,ref,book,tile,shared,closed,*,observer=None,baskets=False):
    stream,n,audit=book.stream,int(dev.p),ref is not None
    result=dict(width=int(dev.width),audit=audit,budget=budget,days=[],settled=0,
                host_before=frame.resident_bytes(e.state),ready=pool.used_bytes())
    events=Events(dev,book)
    first,last=dev.cp.cuda.Event(),dev.cp.cuda.Event()
    dev.stream.synchronize()
    start=perf_counter()
    for i in range(money.WINDOW):
        events.rows.clear()
        cpu=process_time()
        t=perf_counter()
        first.record(dev.stream)
        if ref:
            ref.begin(e)
        book.begin(e)
        snap,info=dev.step(e,full=False)
        row=dev.readout.record(e,snap)
        if (info['layout']['mean_friends']!=min(100,e.cycle-1) or not np.isfinite(e.state.stock).all()
                or e.state.stock.min()<0 or info['accepted']!=info['consumption']+info['inventory']
                or dev.pages.folds!=(closed+i+1)*n):
            raise ValueError('Invalid day, network or close')
        result['settled']+=int(info['accepted'])
        if ref:
            ref.end(e,row,info)
        book.end(e,row,info)
        book.verify_count(result['settled'])
        last.record(dev.stream)
        dev.stream.synchronize()
        clocks=dict(process_seconds=process_time()-cpu,
                    stream_seconds=dev.cp.cuda.get_elapsed_time(first,last)*.001,**events.summary())
        result['days'].append(dict(day=e.cycle,trades=int(info['accepted']),stale=int(info['stale']),
             groups=int(info['layout']['groups']),schedule=g.sha(dev.ordered),wall=perf_counter()-t,
             mean=float(row['living_standard_mean']),block_count=dev.pages.bank.check(),
             history=dev.pages.bank.stats,gpu_used=pool.used_bytes(),gpu_reserved=pool.total_bytes(),
             high_water=book.peak,writes=len(stream.bounds),contacts=info['layout']['mean_friends'],
             host_memory=opening.peak_memory(),clocks=clocks))
        if baskets:
            from scripts.gpu_basket_mix import daily
            result['days'][-1]['mix']=daily(row,info,dev.counts,book.days[-1],book.quote)
    book.emit=events.original
    result['through_days']=perf_counter()-start
    if audit:
        g.need(trial.checked==[n*(closed+money.WINDOW)]*2 and trial.pending is None and
               trial.checked_groups[0]==trial.checked_groups[1] and trial.schedule.checks==closed+money.WINDOW,
               'Incomplete packet or calendar audit')
        result.update(calendars=trial.schedule.checks,packets=list(trial.checked))
    expected=ref.close_window() if ref else None
    if audit and shared:
        before=frame.duplicate(e,dev)
        g.need(tile.keys.data.ptr==book.cash.data.ptr and stream.sent==0,
               'Daily workspace does not overlap route keys or was read early')
    result.update(live.close_book(book,module,tile,ref,expected,baskets=baskets))
    if baskets:
        from scripts.gpu_basket_mix import verify
        verify(result)
    dev.stream.synchronize()
    result['elapsed']=perf_counter()-start
    if audit and shared:
        g.need(frame.duplicate(e,dev)==before,'Closing touched economic state')
        result['unchanged']=before
    result['host_after']=frame.resident_bytes(e.state)
    result['host_peak']=opening.peak_memory()
    result['saved_receipts']=sum(a.nbytes for _,_,a in stream.bounds)
    result['saved_index']=sum(x.nbytes for _,x,_ in stream.bounds)
    result['host_chunk']=stream.chunk*32
    result.update(guarded=book.guarded,buffer_limit=book.capacity)
    result['transit']=isinstance(stream,slip.Transit)
    result['short']=sum(len(a) for _,_,a in stream.bounds if a.shape[1]==3)
    g.need(result['transit'] or not result['short'],'Unexpected shortened receipts')
    g.need(result['host_before']==result['host_after']==budget['host_arrays'] and
           result['saved_receipts']==32*result['settled']-8*result['short'] and
           result['saved_index']==result['transfers']*(stream.bins+1)*4,'Changed memory account')
    if observer is not None:
        observer(book,ref,expected)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path,nargs='?')
    parser.add_argument('--cold',type=int,choices=(10000,20000,50000,100000))
    parser.add_argument('--widths',type=int,nargs='+',default=[2048])
    parser.add_argument('--chunk',type=int,default=1<<20)
    parser.add_argument('--copies',type=int,choices=range(1,11),default=1)
    parser.add_argument('--shared',action='store_true')
    parser.add_argument('--common-buffer',action='store_true',
                        help='Use 4096 slots regardless of group limit in each timed window')
    parser.add_argument('--guarded',action='store_true',help='Reserve one full dispatch (automatic for --cold)')
    parser.add_argument('--audit-twice',action='store_true')
    parser.add_argument('--baskets',action='store_true',
                        help='Summarize direct trades separately from their size and basket fulfillment')
    parser.add_argument('--alternating',action='store_true')
    parser.add_argument('--transit',choices=('off','on','abba'),default='off')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    opt.guarded=opt.guarded or opt.cold is not None
    if (opt.out.exists() or not 1<=len(opt.widths)<=8 or
            ((opt.cold is None)==(opt.checkpoint is None)) or
            (opt.cold and (opt.copies!=1 or len(opt.widths)>4)) or
            (opt.alternating and (opt.shared or opt.transit=='abba')) or
            (opt.common_buffer and (not opt.shared or opt.alternating or opt.transit=='abba')) or
            not 262144<=opt.chunk<=4194304 or not all((512 if opt.common_buffer else 1536)<=w<=4096
                                                       for w in opt.widths)):
        parser.error('Choose unused output, up to 8 groups of 10 days, width 1536..4096 or 512..4096 with shared common buffer')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        meta=(dict(config=dict(population=opt.cold),sha256=None,cycle=0)
              if opt.cold else tower.read(opt.checkpoint/'manifest.json'))
        n=g.integer(meta['config']['population'],10_000,100_000 if opt.cold else 20_000)
        if n*opt.copies>100000:
            parser.error('This fixture stops at 100k')
        base=day.Kernels(cp,8,True,True)
        codec=resident.Archive(cp)
        code=frame.compile_stream(cp)
        module,digest=rt.compile_ledger(cp)
        transit=slip.compile_transit(cp) if opt.transit!='off' else None
        quote,emit=combine(cp,guarded=opt.guarded)
        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        result=dict(schema=1,scope=__doc__,gpu=props['name'].decode(),priority=tower.priority(),
                    n=n,state=meta['sha256'],day=meta['cycle'],observer=live.OBSERVER,copies=opt.copies,
                    standard=base.sha256,script=tower.digest(Path(__file__)),calendar=dag.kernel_digest(),
                    stream=code['sha'],quote=quote[1],ledger=digest,emitter=emit[2],reader=emit[3],
                    edges=rt.edges(cp,module),windows=[])
        if opt.baskets:
            result.update(basket_probe=tower.digest(Path(__file__).with_name('gpu_basket_mix.py')),
                          closer=tower.digest(Path(live.__file__)))
        if transit is not None:
            result.update(transit=transit[2],slip_tests=slip.edges(cp,module,transit))
        if opt.cold:
            preflight(cp,{'config':{'population':10000}},1536,opt.chunk,True,
                      shared=opt.shared,transit=transit is not None,guarded=opt.guarded)
            result.update(cold=opt.cold,seed=2161,
                          inputs=[opening.audit_initial(cp,base,code,k,seed)
                                  for k,seed in ((1537,2162),(10000,2161))])
        for i,width in enumerate([1536,*opt.widths]):
            shared=opt.shared
            if opt.alternating:
                shared=i==0 or i%4 in (2,3)
            narrow=transit if opt.transit!='abba' or i==0 or i%4 in (2,3) else None
            fixed=opt.common_buffer and i>0
            records=timed(cp,base,codec,code,opt.checkpoint,module,quote,emit,4096 if fixed else width,opt.chunk,i==0,
                          1 if i==0 else opt.copies,shared=shared,windows=2 if opt.cold or (i==0 and opt.audit_twice) else 1,
                          transit=narrow,cold=10000 if opt.cold and not i else opt.cold,
                          guarded=opt.guarded,group_limit=width if fixed else None,baskets=opt.baskets)
            for record in records:
                for x in result['windows']:
                    if opt.baskets and record['sequence']==x['sequence']==0:
                        g.need(record['baskets']['opening']==x['baskets']['opening'],
                               'Different starting price vector')
                    if (width==x.get('group_limit',x['width']) and x['budget']['n']==record['budget']['n']
                            and x['sequence']==record['sequence']==0):
                        g.need(x['days'][0]['schedule']==record['days'][0]['schedule'],'Changed schedule')
                result['windows'].append(record)
                print(record['budget']['n'],width,shared,i==0,record['elapsed']/10,record['settled'],
                      record['saved_receipts'],max(t['gpu_used'] for t in record['days']),flush=True)
        print(g.publish_local(opt.out,result))


if __name__ == '__main__':
    main()
