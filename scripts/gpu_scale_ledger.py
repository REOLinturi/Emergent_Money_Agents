"""Isolated money-window close at large address counts, not a population run.

Only audited receipts from an actual short continuation (or days 11--20)
are lifted. Each pair keeps its return path. Materialize one tile at a
time; never persist or publish the trade tape or any private state.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import gpu_exchange as g, gpu_history_frame as frame, gpu_history_joint as joint
from scripts import gpu_history_slip as slip, gpu_route_tiles as rt
from scripts.parallel_lab import day, money_flow as money, resident as r, tower

I=np.int32
SRC=Path(__file__).with_suffix('.cu')
BATCH=2**22


def plan(base,trades,copies,size):
    n=base*copies
    g.need(base in (10000,20000) and 1<=copies<=100 and 1<=trades<=1600*base
           and size<=n<=1000000 and slip.fits(n,size),'Bad base, copies, size or ceiling')
    shape=rt.shape(n,size,trades*copies)
    # A partial first or last copy is possible even in a full-width tile.
    span=min(copies,(size+base-2)//base+1)
    maximum=min(trades*copies,trades*span*2)
    return dict(**shape,copies=copies,max_rows=maximum,host_slab=maximum*32+BATCH*32,
                span=span,slots_per_person=shape['slots']/size)


def capture(cp,path,module):
    data={}
    def receive(book,ref,want):
        raw=np.concatenate([a[start:start+int(offsets[-1])] for start,offsets,a in book.stream.bounds])
        g.need(raw.shape==(book.labels[-1],4) and raw.dtype==np.uint64,'Missing original receipts')
        data.update(raw=raw,fields=ref.ledger.get(),used=ref.used,
                    inputs=[x.get() for x in (book.initial_stock,book.made,book.initial_price)],
                    routes={k:want[k] for k in rt.ROUTES})

    base=day.Kernels(cp,8,True,True)
    code=frame.compile_stream(cp)
    quote,emit=joint.combine(cp,guarded=True)
    source=(tower.read(path/'manifest.json') if path is not None else
            dict(config=dict(population=10000),cycle=0,sha256=None))
    n=source['config']['population']
    g.need(n in (10000,20000) and source['cycle']%10==0,'Need a closed 10k or 20k window')
    budget=joint.preflight(cp,source,1536,2**21,True,shared=True,guarded=True)
    if path is not None:
        e,dev=frame.load(cp,base,r.Archive(cp),code,path,1536,12,shared=True)
    else:
        e,dev=joint.opening.cold(cp,base,code,10000,2161,1536,True)
    records,_=joint.run_windows(e,dev,module,quote,emit,budget,True,True,1 if path else 2,None,
                                True,observer=receive)
    last=records[-1]
    g.need(last['settled']==len(data['raw']) and last['used']==data['used'],'Incomplete audit')
    meta=dict(base=n,days=[v['day'] for v in last['days']],state=last['unchanged'],
              trades=last['settled'],source=source['sha256'],seed=int(e.config.seed),
              entries=data['used'],standard=base.sha256,stream=code['sha'],
              quote=quote[1],emitter=emit[2],reader=emit[3],source_close=last['close'])
    return data,meta


def make_local(cp,work,parts,shape,raw,lo,hi):
    local,head=work
    n,copies=shape['people']//shape['copies'],shape['copies']
    span=(hi-1)//n-lo//n+1
    step=len(local)//(2*span)
    g.need(1<=span<=shape['span'] and step>0,'Local overflow')
    parts.pos=parts.sent=0
    parts.bounds.clear()
    for start in range(0,len(raw),step):
        piece=raw[start:start+step]
        head.fill(0)
        parts.lift(((len(piece)+255)//256,),(256,),(I(n),I(copies),I(lo),I(hi),I(len(piece)),
                   piece,local,head,parts.fault))
        count=int(head.get()[0])
        rt.verify_fault(parts.fault)
        g.need(count<=len(local),'Oversized output')
        if count:
            parts.save(local[:count])
    g.need(0<parts.pos<=shape['max_rows'],'No local receipts or duplicate output')
    return sum(a.nbytes for _,_,a in parts.bounds)


def replay(cp,bank,parts,lo,count,inputs):
    # This is the timed portion of gpu_route_live.close_book for ONE tile.
    parts.sent=0
    cp.cuda.get_current_stream().synchronize()
    start=perf_counter()
    v=bank.visit(parts.n,lo,count,parts.scratch,0,stream=parts.feed(lo//bank.size))
    bank.finish((money.SHARDS,),(128,),(I(count),I(money.WINDOW),v,*inputs,bank.out,bank.fault))
    totals=bank.out.get().sum(axis=0).reshape(-1,100)
    coverage=bank.counts.get().astype(np.int64)
    rt.verify_fault(bank.fault)
    occupied=int(cp.count_nonzero(bank.keys).get())
    elapsed=perf_counter()-start
    g.need(parts.sent==parts.pos,'Spurious or missing feed')
    return v,totals,coverage,occupied,elapsed


def verify(shape,totals,legs,used,views,data):
    k=shape['copies']
    trades=len(data['raw'])*k
    g.need(legs.tolist()==[trades,trades] and used==data['used']*k and trades<=views<=trades*2,
           'Coverage, key count or multiplicity mismatch')
    computed=dict(zip(rt.ROUTES,totals,strict=True))
    money.check_fields(computed)
    return max(rt.equality(name,x,data['routes'][name]*k)[1] for name,x in computed.items())

def experiment(cp,module,prog,transit,data,shape,repeats):
    size,n=shape['tile'],shape['people']
    free=cp.cuda.runtime.memGetInfo()[0]
    host=tower.memory_windows()
    budget=shape['ledger']+data['raw'].nbytes+data['fields'].nbytes+size*10_000+2_000_000_000
    if budget*1.1>free or (host and (min(host.values())<shape['host_slab']+4e9
            or host['available_commit']<shape['host_slab']+budget+4e9)):
        raise MemoryError('Insufficient memory for isolated ledger replay')
    bank=rt.Tile(cp,module,size)
    parts=slip.Transit(cp,module,n,size,shape['max_rows'],BATCH,transit)
    parts.lift=prog.get_function('lift_window')
    check=prog.get_function('check_sums')
    work=(cp.empty((BATCH*2,4),cp.uint64),cp.empty(1,cp.uint32))
    raw=cp.asarray(data['raw'])
    ref=cp.asarray(data['fields'])
    inputs=[cp.asarray(x) for x in data['inputs']]
    errors=cp.empty(size*800,cp.float64)
    totals=np.zeros((repeats,len(rt.ROUTES),100))
    coverage=np.zeros((repeats,2),np.int64)
    populated=[0]*repeats
    times=np.zeros(repeats)
    rows=[]
    for lo in range(0,n,size):
        hi=min(n,lo+size)
        count=hi-lo
        idx=cp.arange(lo,hi)%ref.shape[1]
        local=[cp.ascontiguousarray(array[idx]) for array in inputs]
        t=perf_counter()
        host_bytes=make_local(cp,work,parts,shape,raw,lo,hi)
        row=dict(count=count,views=parts.pos,host=host_bytes,make=perf_counter()-t,
                 batches=len(parts.bounds),seconds=[],residual=[],occupied=[])
        for rep in range(repeats):
            v,x,legs,used,dt=replay(cp,bank,parts,lo,count,local)
            check(((count*800+255)//256,),(256,),(I(ref.shape[1]),I(lo),I(count),v,ref,errors,parts.fault))
            worst=float(cp.max(errors[:count*800]).get())
            rt.verify_fault(parts.fault)
            g.need(worst<=1.,'Individual balances changed')
            row['seconds'].append(dt)
            row['residual'].append(worst)
            row['occupied'].append(used)
            times[rep]+=dt
            totals[rep]+=x
            coverage[rep]+=legs
            populated[rep]+=used
        rows.append(row)
        if len(rows)%10==0 or hi==n:
            print(n,hi,round(times.mean(),4),flush=True)
    views=sum(rec['views'] for rec in rows)
    checks=[verify(shape,*args,views,data) for args in zip(totals,coverage,populated,strict=True)]
    return dict(shape=shape,individual=max(max(v['residual']) for v in rows),
                route=max(checks),legs=coverage.tolist(),used=populated,views=views,
                slot_share=max(max(v['occupied']) for v in rows)/bank.cap,
                counts=n*800,seconds=times.tolist(),median=float(np.median(times)),
                mirrored_bytes=sum(v['host'] for v in rows),
                slab=max(v['host'] for v in rows),device=cp.get_default_memory_pool().used_bytes(),
                before=host,rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--path',type=Path)
    source.add_argument('--cold',action='store_true')
    parser.add_argument('--copies',type=int,nargs='+',default=[10,100])
    parser.add_argument('--tile',type=int,choices=(1600,3200,6400,12800,25600),default=25600)
    parser.add_argument('--repeats',type=int,choices=(1,2,3,4),default=3)
    parser.add_argument('--out',required=True,type=Path)
    opt=parser.parse_args()
    if opt.out.exists() or len(opt.copies)>4:
        parser.error('Choose an unused path and one to four conditions')
    count=10000 if opt.cold else tower.read(opt.path/'manifest.json')['config']['population']
    for k in opt.copies:
        plan(count,1,k,opt.tile)
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        module,ledger=rt.compile_ledger(cp)
        transit=slip.compile_transit(cp)
        source=slip.source()+'\n'+SRC.read_text(encoding='utf-8')
        prog=day.precise(cp,source)
        props=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        data,meta=capture(cp,opt.path,module)
        print(meta['base'],meta['days'][0],meta['trades'],meta['entries'],flush=True)
        result=dict(schema=1,scope=__doc__,gpu=props['name'].decode(),priority=tower.priority(),
                    script=tower.digest(Path(__file__)),joint=tower.digest(Path(joint.__file__)),
                    transit=transit[2],ledger=ledger,lift=g.sha(source.encode()),
                    receipt_batch=BATCH,repeats=opt.repeats,original=meta,results=[])
        for k in opt.copies:
            joint.probe.clear(cp)
            g.need(cp.get_default_memory_pool().used_bytes()<100_000_000,'Unreleased GPU arrays')
            shape=plan(meta['base'],meta['trades'],k,opt.tile)
            result['results'].append(experiment(cp,module,prog,transit,data,shape,opt.repeats))
        print(g.publish_local(opt.out,result))


if __name__=='__main__':
    main()
