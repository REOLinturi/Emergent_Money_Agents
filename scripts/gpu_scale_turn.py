"""Two trading phases and all intervening personal choices for ONE lifted day.

Not a new economic simulator. No calendar generation in the clock, contact
replacement, future learning, roll-up, money observer, or following day.
All changes that can be observed by a later customer here remain live.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from scripts import gpu_exchange as g, gpu_scale_pass as single
from scripts.parallel_lab import day, population, resident, tower

I,F,D=np.int32,np.float32,np.float64
SRC=Path(__file__).with_suffix('.cu')
ORDER=SRC.with_name('gpu_scale_order.cu')
B=10_000
PUBLIC=[31,24,25,23,1]


def portion(s,start,end):
    g.need(s.count(start)==1,'Ambiguous G60 source: '+start)
    tail=s[s.index(start):]
    g.need(end in tail,'No match for '+end)
    return tail[:tail.index(end)]


def program():
    source=day.program(False,False,False)
    head=source[:source.index('struct Incoming {')]
    daybank=portion(source,'struct DayBank {','struct Market {')
    values=portion(daybank,'const double tx=fmax','volatile float* self=')
    mine=portion(daybank,'#define POST','// These four')
    peer=portion(daybank,'POST(peer,RECENT_INVENTORY_INFLOW,','#undef POST')
    peer=mine.split('\n')[0]+'\n'+peer.replace('memory[(p*9','memory[(i*9')
    active=portion(source,'struct Market {','namespace owners {')
    # No ordinary dense double-history writes. The designated buyer
    # writes its own local history and queues the seller's updates.
    active=active.replace('int inventory_stage,float* pending,float* cells,double* memory,float* visits,float* bought,\n        double* scores,double* daily,CUSTOMER_ARGS',
         'int inventory_stage,float* pending,float* cells,double* memory,float* history,double* daily,\n'
         '        const int* rank,Receipt* events,int* first,int* tail,unsigned* top,unsigned capacity')
    active=active.replace('cells,memory,visits,bought,scores,CUSTOMERS,daily,inventory_stage',
                          'cells,memory,history,daily,inventory_stage,rank,events,first,tail,top,capacity')
    active=active.replace('pending+ids[a]*n','pending+a*n')
    active=active.replace(portion(active,'#if !PAGES\n            if(reverse>=0)','#endif')+'#endif','')
    active=active.replace('bank.lost[actor*m.n+','bank.lost[blockIdx.x*m.n+')
    g.need('CUSTOMER' not in active and 'bank.history[' not in active and 'pending+a*n' in active,
           'Unexpected inventory hooks')
    ops=portion(source,'#define READ_G','extern "C" __global__ void packet')
    for key in ('cells+Address(a)','calendar+a*STRIDE','remaining+a*n','remaining[a*n','totals[a*DAY_TOTALS'):
        g.need(key in ops,'Unexpected local reference')
        ops=ops.replace(key,key.replace('(a)','(i)').replace('+a*','+i*').replace('[a*','[i*'))
    body=SRC.read_text(encoding='utf-8')
    for marker,part in [('VALUES',values),('SELF',mine),('PEER',peer),('INVENTORY',active),('OPERATIONS',ops)]:
        g.need(body.count('// '+marker)==1,'Lost template anchor')
        body=body.replace('// '+marker,part)
    return head+body


def seed(cp,ref,engine):
    # Snapshot yesterday's visibility before morning; use the actual G60
    # morning/reset instead of reconstructing it approximately on the host.
    resident.full_for_test(engine,ref)
    s=engine.state
    for a in (s.transparency,s.friend_sold,s.friend_purchased):
        g.need(a.shape==(B,100,100) and a.dtype==F and np.isfinite(a).all(),'Incomplete book')
    ref.status.fill(-10)
    ref.serial.fill(0)
    ref.losses.fill(0)
    ref.totals.fill(0)
    ref.customer[1].fill(-1)
    ref.customer[2].fill(-1)
    ref.customer[3].fill(-2)
    ref.fun.morning((B,),(128,),(I(100),I(100),ref.rules,ref.c,ref.elastic,ref.live,ref.period,
                                  ref.score,ref.links,ref.back))
    preset={k:getattr(ref,k).get() for k in ('signal','wallet','live','memory','period','elastic',
                                             'rules','c','cfg','links','back','v')}
    preset.update(tx=s.transparency,b=s.friend_purchased,h=s.friend_sold)
    g.need(preset['links'].min()>=0 and ref.both and not ref.recognise and
           ref.fun.sha256==g.KERNEL,'Use a complete G60 Both graph')
    for name in ('tx','b','h','v'):
        g.need(preset[name].min()>=0 and preset[name].max()<2**23,'Unsafe count or quote')
    g.need(preset['live'][:,18:20].max()<2**23,'Excessive counters')
    return preset


def safety(n,width,slots):
    # Wider probes are only for the million-address one-day fixture. No
    # multi-day state, trace storage or full G60 cap is enlarged here.
    max_width=8192 if n==100*B else 4096
    g.need(B<=n<=100*B and n%B==0 and 1<=width<=max_width and 32<=slots<=160,'Unsafe shape')
    g.need(max(81000*width,500*n,slots*n)<2**31,'Signed single-day address overflow')
    # One wallet, five current quotes, directed contacts, reverse slots,
    # rank, locks, chronological offsets, checks and two sets of counts.
    total=n*(800+2000+800+64+slots*32)
    return total+width*(81000*4+10100*16+10000*4+40200*4+32*400+9*800+7200)+2_000_000_000


class Book:
    def __init__(self,cp,mod,preset,links,back,plan,slots):
        self.cp=cp
        n=self.n=len(links)
        width=self.width=max(map(len,plan))
        prior=cp.get_default_memory_pool().used_bytes()
        need=safety(n,width,slots)
        free=int(cp.cuda.runtime.memGetInfo()[0])
        host=tower.memory_windows()
        if free<need*1.07+500_000_000 or (host and (host['available_ram']<3e9 or
                host['available_commit']<need+3e9)):
            raise MemoryError(f'Need {need} bytes + margin, GPU free {free}')
        for k in ('restore','start','open_sales','prepare','supply','assemble','inventory','close_quote'):
            setattr(self,k,mod.get_function(k))
        args={k:cp.asarray(x) for k,x in preset.items() if k not in ('links','back')}
        self.base=args
        self.links=cp.asarray(links)
        self.back=cp.asarray(back)
        ordered=np.concatenate(plan)
        rank=np.empty(n,I)
        rank[ordered]=np.arange(n,dtype=I)
        self.rank=cp.asarray(rank)
        self.order=cp.asarray(ordered)
        self.labels=[]
        off=0
        for group in plan:
            self.labels.append(self.order[off:off+len(group)])
            off+=len(group)
        g.need(off==n,'Incomplete schedule')
        self.wallet=cp.empty((n,100),D)
        self.terms=cp.empty((n,5,100),F)
        self.first=cp.empty(n,I)
        self.tail=cp.empty(n,I)
        self.seen=cp.empty(n,I)
        self.top=cp.asarray(np.array([0,0,n*slots],np.uint32))
        self.events=cp.empty((n*slots,4),cp.uint64)
        self.locks=cp.zeros(n,I)
        self.status=cp.empty((2,n,3),I)
        self.cells=cp.empty((width,32,100),F)
        self.memory=cp.empty((width,9,100),D)
        self.history=cp.empty((width,100,402),F)
        self.period=cp.empty((width,7),F)
        self.pending=cp.empty((width,100),F)
        self.spoil=cp.empty_like(self.pending)
        self.losses=cp.empty((width,100),D)
        self.totals=cp.empty((width,13),D)
        self.info=cp.empty((width,81000),F)
        self.stock=cp.empty((width,10100),D)
        self.image=cp.empty_like(self.stock)
        self.obs=cp.empty((width,10000),F)
        self.idle=cp.empty(width,I)
        self.pay=cp.empty(width,I)
        self.dummy=cp.zeros(1,I)
        self.no_trace=cp.empty(1,D)
        self.used=cp.get_default_memory_pool().used_bytes()-prior
        g.need(self.used<=need,'Allocation exceeds budget')

    def reset(self):
        self.start((self.n,),(128,),(self.base['wallet'],self.base['live'],self.wallet,self.terms,
                                    self.first,self.tail))
        self.top[:2].fill(0)
        self.locks.fill(0)
        self.status.fill(-10)
        self.seen.fill(-1)

    def visit(self,ids,observe=None,trace=None):
        b=self.base
        m=I(len(ids))
        grid=((int(m)+31)//32,)
        self.restore((int(m),101),(128,),(ids,self.links,self.back,b['live'],b['memory'],b['period'],
                b['v'],b['b'],b['h'],self.cells,self.memory,self.period,self.history,self.totals))
        self.open_sales(grid,(32,),(ids,m,self.first,self.events,self.top,self.cells,self.memory,self.history,self.seen))
        args=(m,I(100),ids)
        terms=(b['rules'],b['c'])
        state=(self.cells,self.period,self.wallet,self.pending,self.totals)
        self.losses[:m].fill(0.)
        self.prepare(grid,(32,),(*args,*terms,b['elastic'],*state))
        if observe:
            observe('prepare',self,ids)
        for stage in range(2):
            self.assemble((int(m),101),(128,),(ids,self.links,self.back,self.rank,b['live'],b['signal'],b['tx'],
                    b['c'],self.cells,self.history,self.wallet,self.terms,self.info,self.image,I(stage)))
            if observe:
                observe('packet'+str(stage),self,ids)
            decisions,serial,tickets=(self.no_trace,self.dummy,self.dummy) if trace is None else trace
            if trace is not None:
                serial.fill(0)
            self.inventory((int(m),),(128,),(I(100),I(100),I(10000),I(trace is not None),ids,b['cfg'],self.info,
                self.image,self.stock,self.obs,self.idle,decisions,self.pay,self.no_trace,self.locks,
                self.wallet,serial,tickets,self.idle,I(65536),self.info,self.info,self.back,self.losses,
                self.status[stage],I(stage),self.pending,self.cells,self.memory,self.history,self.totals,
                self.rank,self.events,self.first,self.tail,self.top,np.uint32(len(self.events))))
            if observe:
                observe('trade'+str(stage),self,ids)
            self.supply(grid,(32,),(*args,I(stage),*terms,*state))
            if observe:
                observe('supply'+str(stage),self,ids)
        self.close_quote((int(m),),(128,),(ids,b['c'],self.cells,self.memory,self.wallet,self.terms,self.spoil))
        if observe:
            observe('finish',self,ids)

    def validate(self):
        cp=self.cp
        result=self.status.get()
        top,fault,capacity=map(int,self.top.get())
        g.need(fault==0 and 0<=top<=capacity==len(self.events),'Receipt safety failure')
        bad=np.argwhere(result<0)
        if len(bad):
            raise ValueError('Incomplete turn',bad[:1],result[tuple(bad[0,:2])])
        g.need(not cp.any(self.locks).item() and int(self.seen.min().get())>=0 and
               int(self.seen.sum(dtype=cp.int64).get())==top,'Incomplete or duplicated seller journal')
        g.need(cp.isfinite(self.wallet).all().item() and self.wallet.min().item()>=0 and
               cp.isfinite(self.terms).all().item() and self.terms.min().item()>=0,'Unsafe final quotes')
        g.need(np.all(result[:,:,0]>=result[:,:,1]+result[:,:,2]) and
               top<=int(result[:,:,1].sum()),'Bad totals')
        gross=result.sum(1,dtype=np.int64)
        return dict(trades=int(gross[:,1].sum()),consumption=int(gross[0,1]),inventory=int(gross[1,1]),
                    stale=int(gross[:,2].sum()),attempts=int(gross[:,0].sum()),incoming=top,
                    peak=int(result[:,:,0].max()),peak_incoming=int(self.seen.max().item()))


def distinct(links,order):
    """No two active turns share a single person, buyer or seller."""
    taken=[0]*len(links)
    plans=[]
    for a in order:
        busy=taken[a]
        for p in links[a]:
            busy|=taken[p]
        bit=(busy+1)&~busy
        group=bit.bit_length()-1
        if group==len(plans):
            plans.append([])
        plans[group].append(a)
        taken[a]|=bit
        for p in links[a]:
            taken[p]|=bit
    return [np.asarray(row,I) for row in plans]


def exact(tag,x,y):
    # Fail on the first different observation; never issue a partial result.
    if x.shape!=y.shape or x.dtype!=y.dtype or not np.array_equal(x,y):
        if x.shape!=y.shape or x.dtype!=y.dtype:
            raise ValueError(tag,x.shape,y.shape,x.dtype,y.dtype)
        idx=tuple(np.argwhere(x!=y)[0])
        raise AssertionError(tag,idx,x[idx],y[idx])


def verify(cp,engine,ref,mod,b,limit,slots,oracle=None):
    # Order mutually isolated turns together solely for the oracle. Timing
    # below uses the ordinary G60 calendar, not these independent groups.
    order=day.calendar(B,engine.config.seed,engine.cycle)
    if oracle is None:
        plans=distinct(b['links'],order)
        tape=None
    else:
        plans,_=population.fast_batches(b['links'],engine.config.seed+engine.cycle*1000003,ref.width)
        w=max(map(len,plans))
        tape=(cp.empty((w,10000,13),D),cp.zeros(1,I),cp.empty((w,10000),I))
    ordered=np.concatenate(plans)
    ref.begin_quotes(ordered)
    book=Book(cp,mod,b,b['links'],b['back'],plans,slots)
    book.reset()
    class Trace:
        def __init__(self):
            self.data={}
            self.sales={}
        def __call__(self,name,bench,ids):
            if name.startswith('packet'):
                self.data[name]=(bench.info[:len(ids)].get(),bench.image[:len(ids)].get())
            if name in ('prepare','supply0','supply1'):
                self.data[name]=(bench.cells[:len(ids)].get(),bench.memory[:len(ids)].get(),
                                 bench.period[:len(ids)].get(),bench.pending[:len(ids)].get())
            if tape is not None and name.startswith('trade'):
                self.sales[int(name[-1])]=collect(cp,bench,ids,tape)
    checks=unilateral=prior=0
    done=0
    for idx,group in enumerate(plans):
        ids=book.labels[idx]
        m=len(group)
        trace=Trace()
        book.visit(ids,trace,tape)
        if book.top.get()[1]:
            raise RuntimeError('Invalid seller update during verification')
        grid=((m+31)//32,)
        first=(I(m),I(100),ids)
        terms=(ref.rules,ref.c)
        personal=(ref.live,ref.period,ref.wallet,ref.pending,ref.totals)
        ref.fun.prepare(grid,(32,),(*first,*terms,ref.elastic,*personal))
        def local(key):
            fields=(ref.live,ref.memory,ref.period,ref.pending)
            for name,x,want in zip(('cells','memory','period','need'),fields,trace.data[key],strict=True):
                exact(key+' '+name,want,x[ids].get())
        local('prepare')
        for stage in range(2):
            if oracle is None:
                ref.trade(ids,stage)
            else:
                replay(cp,oracle,ref,ids,stage,trace.sales[stage])
            for x,want in zip((ref.info,ref.image),trace.data['packet'+str(stage)],strict=True):
                exact('offers stage '+str(stage),want,x[:m].get())
                checks+=want.size
            exact('count',book.status[stage,ids].get(),ref.status[stage,ids].get())
            ref.fun.supply(grid,(32,),(*first,I(stage),*terms,*personal))
            local('supply'+str(stage))
        ref.fun.finish((m,),(128,),(I(100),I(100),ids,ref.links,ref.c,ref.live,ref.memory,ref.period,
                     ref.wallet,ref.v,ref.b,ref.h,ref.tx,ref.signal,*ref.extra,*ref.finish_inputs))
        exact('quotes',book.terms[ids].get(),ref.live[ids].get()[:,PUBLIC])
        exact('losses',book.losses[:m].get(),ref.losses[ids].get())
        exact('spoilage',book.spoil[:m].get(),ref.live[ids].get()[:,22])
        exact('totals',book.totals[:m].get()[:,:12],ref.totals[ids].get()[:,:12])
        everyone=cp.concatenate((ids,ref.links[ids].ravel()))
        exact('bank',book.wallet[everyone].get(),ref.wallet[everyone].get())
        unilateral+=int(np.sum(b['back'][group]<0))
        prior+=int(book.seen[ids].sum().get())
        done+=m
        if done>=limit:
            break
    g.need(not cp.any(ref.locks).item() and not ref.customer[5].get()[0],'Bad reference')
    g.need(ref.pages.check()>=0 and checks==done*182200,'Incomplete packet comparison')
    proof=dict(checked=done,packets=checks,unilateral=unilateral,early=prior,groups=idx+1)
    if done==B:
        proof.update(book.validate())
    return proof


def collect(cp,bench,ids,tape):
    size=len(ids)
    rows,serial,tickets=tape
    lengths=bench.idle[:size].get()
    g.need(lengths.min()>=0 and int(lengths.sum())==int(serial.get()[0]),'Fault or missing ticket')
    r,c=np.nonzero(np.arange(10000)[None,:]<lengths[:,None])
    log=np.empty((len(r),14),D)
    log[:,:13]=rows[r,c].get()
    log[:,13]=r
    order=tickets[r,c].get()
    idx=np.argsort(order)
    exact('tickets',order[idx],np.arange(len(r),dtype=I))
    for col in (3,4,5):
        x=log[:,col]
        g.need(np.all((x>=0)&(x<100)&(x==x.astype(I))),'Bad good or slot')
    g.need(np.isfinite(log).all(),'Invalid audit row')
    return log[idx]


def replay(cp,oracle,d,ids,stage,log):
    m=len(ids)
    d.fun.packet((m,101),(128,),(d.g,d.k,ids,d.links,d.back,d.live,d.tx,d.h,d.wallet,
        F(d.config.initial_transparency),I(stage),d.info,d.image,I(0),d.prior_calls,*d.extra,*d.quote_inputs))
    status=cp.zeros(1,I)
    oracle((1,),(1,),(I(len(log)),I(stage),cp.asarray(log),d.info,ids,d.links,d.back,d.wallet,d.pending,
        d.live,d.memory,d.v,d.b,d.score,d.totals,d.losses,status,d.cfg,*d.customer,*d.extra))
    err=int(status.get()[0])
    g.need(err==0,f'Ordered settlement mismatch {err}')
    rows=log[:,13].astype(I)
    counts=np.column_stack([np.bincount(x,minlength=m) for x in
                           (rows,rows[log[:,6]==0],rows[log[:,6]==7])]).astype(I)
    d.status[stage,ids]=cp.asarray(counts)

def timed(cp,mod,b,k,width,slots,repeats,seed):
    t=perf_counter()
    links,back=population.lift(b['links'],k,seed)
    build=perf_counter()-t
    t=perf_counter()
    plans,graph=population.fast_batches(links,seed+1,width)
    schedule=perf_counter()-t
    stats=single.audit_plan(links,plans)
    g.need(graph['mean_friends']==100 and stats['maximum']<=width,'Wrong contact budget')
    print(len(links),width,stats['groups'],'groups',flush=True)
    single.probe.clear(cp)
    book=Book(cp,mod,b,links,back,plans,slots)
    trials=[]
    for rep in range(repeats):
        book.reset()
        stream=cp.cuda.get_current_stream()
        stream.synchronize()
        t=perf_counter()
        for ids in book.labels:
            book.visit(ids)
        stream.synchronize()
        seconds=perf_counter()-t
        row=book.validate()
        row['seconds']=seconds
        trials.append(row)
        print(rep+1,round(seconds,3),row['trades'],row['peak'],row['incoming'],flush=True)
    return dict(n=len(links),width=width,links=g.sha(links),back=g.sha(back),copies=k,
                unreturned=int(np.count_nonzero(back<0)),build=build,calendar=schedule,
                **stats,repeats=trials,seconds=median(v['seconds'] for v in trials),
                allocated=book.used)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--widths',type=int,nargs='+',default=[512,2048,4096],
                        help='256..4096, or up to 8192 only with --copies 100')
    parser.add_argument('--copies',type=int,nargs='+',default=[10,100])
    parser.add_argument('--slots',type=int,default=80)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--seed',type=int,default=2281)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    if (opt.out.exists() or not 1<=opt.repeats<=5 or not 1<=len(opt.widths)<=6 or
            not 1<=len(opt.copies)<=4 or min(opt.widths)<256):
        parser.error('Choose bounded trials and an unused output name')
    for w in opt.widths:
        for k in opt.copies:
            safety(k*B,w,opt.slots)
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        host=tower.memory_windows()
        if host and min(host.values())<8_000_000_000+max(opt.copies)*100_000_000:
            raise MemoryError('Insufficient memory for graph and GPU arrays')
        checks=tower.read(opt.checkpoint/'manifest.json')
        g.need(checks['config']['population']==B and checks['width']==512 and checks['cycle']>=500,
               'Use a mature 10000-person G60 checkpoint')
        src=program()
        other=day.program(8,True,True)+'\n'+ORDER.read_text(encoding='utf-8')
        mod=day.precise(cp,src)
        replay_order=day.precise(cp,other).get_function('audit_sales')
        base=day.Kernels(cp,8,True,True)
        doc=dict(schema=1,scope=__doc__,gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode(),
                 seed=opt.seed,simulation_seed=checks['config']['seed'],archive=checks['sha256'],day=checks['cycle'],
                 script=tower.digest(Path(__file__)),kernel=g.sha(src.encode()),oracle=g.sha(other.encode()),
                 standard=base.sha256,priority=tower.priority(),slots=opt.slots,rows=[])
        for name,validator in [('independent',None),('competition',replay_order)]:
            single.probe.clear(cp)
            engine,ref=resident.Archive(cp).restore(opt.checkpoint,base)
            b=seed(cp,ref,engine)
            doc[name]=verify(cp,engine,ref,mod,b,B,opt.slots,validator)
            print(name,doc[name],flush=True)
            del ref,engine
            if validator is None:
                del b
        for j,w in enumerate(opt.widths):
            for k in opt.copies[::1 if j%2==0 else -1]:
                r=timed(cp,mod,b,k,w,opt.slots,opt.repeats,opt.seed)
                for prev in doc['rows']:
                    if prev['n']==r['n']:
                        g.need(all(prev[f]==r[f] for f in ('links','back','unreturned')),'Changed topology')
                        if prev['width']==w:
                            g.need(prev['order']==r['order'] and prev['sizes']==r['sizes'],'Changed plan')
                doc['rows'].append(r)
        print(g.publish_local(opt.out,doc))


if __name__=='__main__':
    main()
