"""Direct G60 archive input for the short history experiment.

No regular GPU history allocation. Host carries only fields used by the
thin export, market, archive and metrics. Reconstruct the unmodified byte
stream and hash it, not just welfare or a sample of account balances.
The test refuses to publish a checkpoint or exceed the G60 population cap.
"""
from __future__ import annotations

import argparse
from copy import copy
import ctypes
from dataclasses import asdict,fields,replace
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts import gpu_exchange as g, gpu_history_short as hs, gpu_width_probe as probe
from scripts.parallel_lab import day, readout, resident as r, tower

I,U,F,D=np.int32,np.uint32,np.float32,np.float64
SRC=Path(__file__).with_suffix('.cu')
READ_FIELDS=('role','produced_this_period','efficiency','spoilage','need','stock',
             'innate_efficiency','cycle_time_budget','friend_id','friend_activity',*day.CALENDAR)
RESET=('sold_this_period','purchased_this_period')
TRADE_RESET=('active_friend_slot','active_friend_id','candidate_need_good','candidate_offer_good')
TRADE=(*day.POSTINGS,'accepted_mask','accepted_quantity')
STREAMS=('frame_codes','frame_visits','frame_mask','frame_values')


def partial(c):
    """Derive dtypes from the current engine, never untrusted metadata."""
    n=c.population
    g.need(103<=n<=100_000 and c==r.scaled_config(c.seed,'retail',n,100,100),'Wrong config')
    base=r.fresh(replace(c,population=128))
    s=base.state
    def expand(arr):
        if len(arr)!=128:
            raise ValueError('Wrong first dimension')
        return np.empty((n,*arr.shape[1:]),arr.dtype)
    t={k:expand(getattr(s.trade,k)) for k in TRADE}
    # These are reset in the host runner but never read by the dated
    # device or readout. A read outside the thin path should fail loudly.
    t.update({k:np.empty(0,getattr(s.trade,k).dtype) for k in TRADE_RESET})
    args={k:expand(getattr(s,k)) for k in READ_FIELDS}
    args.update({k:np.empty(0,getattr(s,k).dtype) for k in RESET})
    args.update(market=s.market,trade=SimpleNamespace(**t),
                base_need=np.broadcast_to(c.base_need_vector(),(n,100)))
    e=r.SimulationEngine(c,base.backend,SimpleNamespace(**args))
    e._day_full=False
    e._thin_device=True
    return e


def resident_bytes(s):
    """Count buffers, not virtual sizes of broadcast views or process RSS."""
    def values(obj):
        if isinstance(obj,SimpleNamespace):
            return vars(obj).values()
        return (getattr(obj,x.name) for x in fields(obj))
    arrays=[*values(s),*values(s.trade),*values(s.market)]
    owners={}
    for x in arrays:
        if not isinstance(x,np.ndarray):
            continue
        while isinstance(x.base,np.ndarray):
            x=x.base
        owners[id(x)]=x.nbytes
    return sum(owners.values())


class StreamBook(hs.Current):
    def __init__(self,dev,code,pages):
        self.original=None
        self.n,self.k=int(dev.p),100
        self.finished=dev.cp.ones(self.n,I)
        self.seeded=dev.cp.ones(1,I)
        self.bank=hs.Tape(dev.cp,self.n,dev.width,pages)
        self.fn=code
        self.current=dev.info
        self.folds=0
        self.args=(self.finished,*self.bank.args)
        for key in hs.KERNELS:
            setattr(dev.fun,key,self.fn[key])
        dev.fun.finish=self.finish


def compile_stream(cp):
    source=hs.program('compact')+'\n'+SRC.read_text(encoding='utf-8')
    mod=day.precise(cp,source)
    keys=(*hs.KERNELS,*STREAMS,'recode','recede','reserve_words','store_words','check_limits')
    return dict(sha=g.sha(source.encode()),fused=True,**{k:mod.get_function(k) for k in keys})


class FrameDay(day.Day):
    """Allocate only the target layout. Use the same inherited day methods."""
    def __init__(self,cp,kernels,e,width,pages,code,*,shared=False):
        if not 256<=width<=4096 or not 10<=pages<=18:
            raise ValueError('Unsafe scratch size')
        n=e.config.population
        self.cp,self.config,self.fun=cp,e.config,copy(kernels)
        self.fun.sha256=code['sha']
        self.stream=cp.cuda.get_current_stream()
        self.cycle,self.width,self.trace_limit=0,width,0
        self.both,self.recognise,self.fast_schedule=True,False,True
        self.mode,self.at_boundary='Both',None
        self.p,self.g,self.k=I(n),I(100),I(100)
        self.c,self.rules,self.cfg=map(cp.asarray,day.parameters(e.config,e.state.base_need))
        # Device-resident arrays overwritten from the frame, never staged
        # through a second economy. Their schema is checked before import.
        self.live=cp.empty((n,day.WIDE,100),F)
        self.memory=cp.empty((n,9,100),D)
        self.period=cp.empty((n,len(day.CALENDAR)),F)
        for k in ('wallet','signal','score','old','older','losses'):
            setattr(self,k,cp.empty((n,100),D))
        for k in ('links','back','stamp'):
            setattr(self,k,cp.empty((n,100),I))
        for k in ('prior_activity','v','seen','pending'):
            setattr(self,k,cp.empty((n,100),F))
        self.tx=cp.empty(1,cp.uint8)
        self.elastic=cp.empty_like(cp.asarray(e.state.market.elastic_need))
        self.order,self.finish_rank=cp.empty(n,I),cp.empty(n,I)
        self.calls,self.prior_calls=cp.zeros(1,F),cp.zeros(1,F)
        self.customer=(I(1),cp.empty(n,I),cp.empty(n,I),cp.empty(n*100,I),
                       cp.empty(n*100,D),cp.zeros(1,I),I(0),self.calls)
        self.changes,self.totals=cp.empty((n,5),I),cp.empty((n,13),D)
        self.status=cp.empty((2,n,3),I)
        self.locks,self.serial=cp.zeros(n,I),cp.zeros(1,I)
        self.image=cp.empty((width,10100),D)
        self.local=cp.empty_like(self.image)
        self.evidence=cp.empty((width,10000),F)
        self.idle,self.pay=cp.empty(width,I),cp.empty(width,I)
        if shared:
            # Labelled only for disposable observers. Views do not overlap
            # during the day; close_book reuses them after its last read.
            self.close_scratch=cp.empty(width*81000+n*1400,F)
            self.info=self.close_scratch[n*1400:].reshape(width,81000)
        else:
            self.info=cp.empty((width,81000),F)
        self.trace,self.tickets=cp.empty((width,1,13),D),cp.empty((width,1),I)
        self.b,self.h=cp.empty(1,F),cp.empty(1,F)
        self.pages=StreamBook(self,code,pages)
        self.extra=self.pages.args
        self.readout=readout.Reports(self)
        self.quote_inputs=(self.prior_activity,self.stamp,self.older,self.old,
                           self.signal,self.c,self.finish_rank)
        self.finish_inputs=(self.prior_activity,self.stamp,self.finish_rank)
        self.contact_inputs=(self.stamp,)

    def step(self,e,*,full=False,verify_compact=False):
        if full or verify_compact:
            raise ValueError('No full host mirror')
        return super().step(e,full=False)


def import_history(dev,reader,start=0,n=None):
    cp,book=dev.cp,dev.pages
    n=book.n if n is None else n
    g.need(0<=start and n>0 and start+n<=book.n,'Bad import range')
    fn,bank=book.fn,book.bank
    cells=pages=changed=exceptional=0
    for part in r.blocks(n):
        first,count=(part.start+start)*100,part.stop-part.start
        masks=reader.get((count*100,7),U)
        ptr=r.prefix(masks)
        length=int(ptr[-1])
        values=reader.get(length,F)
        g.need(np.isfinite(values).all() and not np.any(values<0),'Invalid history')
        visits=r.read_deltas(reader,length)
        ids=cp.arange(part.start+start,part.stop+start,dtype=I)
        index=cp.asarray(ptr)
        fn['frame_codes']((count*100,),(224,),(I(first),cp.asarray(masks),index,
                                              cp.asarray(values),bank.tmp,*bank.args))
        bank.write(fn,ids,pending=True)
        fn['frame_visits']((count,),(128,),(I(first),index,cp.asarray(visits),*bank.args))
        bank.check()
        cells+=length
        pages+=int(((np.diff(ptr)+15)//16).sum())
        changed+=int(np.count_nonzero(visits))
        exceptional+=int(np.count_nonzero(visits>=224))
    return dict(cells=cells,changed=changed,exceptional=exceptional),pages


def export_history(dev,send,lo=0,n=None):
    cp,book=dev.cp,dev.pages
    n=book.n if n is None else n
    g.need(0<=lo and n>0 and lo+n<=book.n,'Bad export range')
    fn,bank=book.fn,book.bank
    cells=pages=changed=exceptional=0
    for part in r.blocks(n):
        start,count=(part.start+lo)*100,(part.stop-part.start)*100
        bits=cp.empty((count,7),U)
        fn['frame_mask']((count,),(224,),(I(start),bits,*bank.args))
        masks=bits.get()
        send(masks)
        ptr=r.prefix(masks)
        length=int(ptr[-1])
        if length:
            raw,visits=cp.empty(length,U),cp.empty(length,U)
            fn['frame_values']((count,),(224,),(I(start),bits,cp.asarray(ptr),
                                                raw,visits,*bank.args))
            send(raw.get())
            delta=visits.get()
            bits,hits=r.packed_deltas(delta)
            send(bits)
            send(hits)
            cells+=length
            pages+=int(((np.diff(ptr)+15)//16).sum())
            changed+=len(hits)
            exceptional+=int(np.sum(hits>=224))
        bank.check()
    return dict(cells=cells,changed=changed,exceptional=exceptional),pages


def send_base(e,dev,send):
    for _,a in r.state_tables(e,dev):
        for part in r.blocks(len(a)):
            w=a[part]
            send(w if isinstance(w,np.ndarray) else w.get())


def duplicate(e,dev):
    digest=hashlib.sha256()
    def send(a):
        if a.size:
            digest.update(np.ascontiguousarray(a))
    send_base(e,dev,send)
    export_history(dev,send)
    return digest.hexdigest()


def validate(path,meta,kernel,codec):
    cfg=meta['config']
    n=g.integer(cfg['population'],103,100_000)
    c=r.scaled_config(cfg['seed'],'retail',n,100,100)
    g.need(meta['manifest_sha256']==r.fingerprint(meta) and meta['version']==1 and
           meta['mode']=='Both' and meta['kernel']==kernel.sha256==g.KERNEL and
           meta['archive']==codec.digest and meta['pages']==8 and meta['width']==512 and
           meta['block']==r.BLOCK and meta['bytes']==(path/'body.bin').stat().st_size and
           meta['cycle']>=100 and json.loads(json.dumps(asdict(c)))==cfg,
           'Not a supported G60 archive')
    return c


def load(cp,kernel,codec,code,path,width,pages,*,shared=False):
    meta=tower.read(path/'manifest.json')
    config=validate(path,meta,kernel,codec)
    with (path/'body.bin').open('rb') as file:
        return read_body(cp,kernel,code,width,pages,shared,meta,config,r.Stream(file))


def read_body(cp,kernel,code,width,pages,shared,meta,config,reader):
    e=partial(config)
    dev=FrameDay(cp,kernel,e,width,pages,code,shared=shared)
    g.need(r.layout(e,dev)==meta['schema'],'State layout differs')
    for key,a in r.state_tables(e,dev):
        for part in r.blocks(len(a)):
            x=reader.get(a[part].shape,a.dtype)
            if np.issubdtype(x.dtype,np.floating) and not np.isfinite(x).all():
                raise ValueError('Non-finite snapshot: '+key)
            if key=='stamp' and (x.min() < -1 or x.max()>1):
                raise ValueError('Invalid order')
            if isinstance(a,np.ndarray):
                a[part]=x
            else:
                a[part].set(x)
    g.need(reader.file.tell()==meta['base_bytes'],'Misaligned state')
    counts,pool=import_history(dev,reader)
    g.need(reader.file.tell()==meta['bytes'] and reader.sha.hexdigest()==meta['sha256']
           and not reader.file.read(1) and counts==meta['counts'] and pool==meta['recorded'],
           'Corrupt state')
    e.cycle=dev.cycle=int(meta['cycle'])
    e.history=[r.MetricsSnapshot(**entry) for entry in meta['history']]
    g.need(e.history[-1].cycle==e.cycle,'Missing day')
    e._desk_revisions=meta['revisions']
    for key in r.METRICS:
        setattr(e,key,meta['metrics'][key])
    for key in fields(e.state.market):
        if not isinstance(getattr(e.state.market,key.name),np.ndarray):
            setattr(e.state.market,key.name,meta['scalar'][key.name])
    dev.elastic.set(e.state.market.elastic_need)
    dev.export(e,full=False,after_step=True)
    r.validate_links(e.state.friend_id)
    dev.at_boundary=e
    if duplicate(e,dev)!=meta['sha256']:
        raise AssertionError('Changed bytes on device round trip')
    return e,dev


def forecast(n,width,pages):
    from scripts.parallel_lab import budget
    original=budget.projected(n,8,width=width)
    removed=original['index']+original['pool']+n*132+min(n,512)*100*100*8
    short=sum(hs.bound(n,width,pages).values())
    total=original['total']-removed+short
    return dict(n=n,width=width,original=original['total'],removed=removed,
                short=short,device=total,min_free=1_000_000_000+(total*11+9)//10)


def run(cp,kernel,codec,code,path,width,pages,days):
    probe.clear(cp)
    meta=tower.read(path/'manifest.json')
    config=validate(path,meta,kernel,codec)
    n=config.population
    budget=forecast(n,width,pages)
    free=int(cp.cuda.runtime.memGetInfo()[0])
    host=tower.memory_windows()
    if free<budget['min_free'] or (host and min(host.values())<3_000_000_000+n*47_500):
        raise MemoryError('Insufficient memory for direct load')
    t=perf_counter()
    e,dev=load(cp,kernel,codec,code,path,width,pages)
    elapsed=perf_counter()-t
    pool=cp.get_default_memory_pool()
    pool.free_all_blocks()
    used=pool.used_bytes()
    g.need(used<budget['min_free'],'Memory scenario inconsistent')
    data=dict(n=n,day=e.cycle,state=meta['sha256'],checked_bytes=meta['bytes'],budget=budget,
              load_check_s=elapsed,host_arrays=resident_bytes(e.state),device_arrays=used,days=[])
    for i in range(days):
        row=hs.day_stats(dev,e)
        g.need(dev.pages.folds==(i+1)*n,'Skipped close')
        row['blocks']=dev.pages.bank.check()
        row['overflow']=dev.pages.bank.stats
        data['days'].append(row)
    data['exit_arrays']=resident_bytes(e.state)
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--width',type=int,default=2048)
    parser.add_argument('--pages',type=int,default=12)
    parser.add_argument('--days',type=int,default=1)
    parser.add_argument('--out',required=True,type=Path)
    opt=parser.parse_args()
    if (opt.out.exists() or not 1<=opt.days<=10 or not 256<=opt.width<=4096 or
            not 10<=opt.pages<=18 or opt.days*len(opt.paths)>100):
        parser.error('Choose unused output, short test, width 256..4096, pages 10..18')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        kernel=day.Kernels(cp,8,True,True)
        codec=r.Archive(cp)
        code=compile_stream(cp)
        hs.edge_cases(cp,code)
        data=dict(schema=1,scope=__doc__,priority=tower.priority(),code=code['sha'],
                  standard=kernel.sha256,script=tower.digest(Path(__file__)),rows=[])
        for path in opt.paths:
            row=run(cp,kernel,codec,code,path,opt.width,opt.pages,opt.days)
            print(row['n'],row['day'],row['host_arrays'],row['device_arrays'],
                  round(row['load_check_s'],3),flush=True)
            data['rows'].append(row)
        print(g.publish_local(opt.out,data))


if __name__ == '__main__':
    main()
