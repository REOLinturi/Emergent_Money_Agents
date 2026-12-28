"""Matched first customers: separate competition for stock from direct orders.

Private, offline observation only. No simulated future after a truncated visit,
no access to this information from an agent and no new settlement rule.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path

import numpy as np

from scripts import gpu_scale_turn as turn, gpu_exchange as g
from scripts.parallel_lab import resident, population, day, tower

I=np.int32


def nests(links,seed,width,step):
    """Align the same colour, using the original shuffle before each sort."""
    fine,stats=population.fast_batches(links,seed,step)
    wide,_=population.fast_batches(links,seed,width)
    start=0
    rows=[]
    for group in wide:
        stop=start+(len(group)+step-1)//step
        members=np.concatenate(fine[start:stop])
        g.need(np.array_equal(np.sort(members),group),'Calendars do not nest')
        rows.append(members)
        start=stop
    g.need(start==len(fine) and stats['mean_friends']==100,'Unmatched calendar')
    return rows


def independent(links,row,minimum=32):
    taken=set()
    out=[]
    for i in row:
        if taken.isdisjoint(links[i]):
            taken.update(links[i])
            out.append(i)
            if len(out)==minimum:
                return np.array(out,I)
    raise ValueError('Insufficient independent sellers')


def first(ids,links):
    g.need(len(np.unique(ids))==len(ids) and 0<=ids.min() and ids.max()<len(links),
           'Invalid customers')
    other=np.ones(len(links),bool)
    other[ids]=False
    g.need(links[ids].min()>=0 and other[links[ids]].all(),'Contact within group')
    rank=np.empty(len(links),I)
    rank[ids]=np.arange(len(ids),dtype=I)
    rank[other]=np.arange(len(ids),len(links),dtype=I)
    return rank


def gates(x,y,need,capacity):
    # G60 inventory.cu::supplies and ::accepts test float thresholds.
    return (x>need.astype(np.float32)+np.float32(1),
            y<capacity.astype(np.float32)-np.float32(1))


def contrast(order,other):
    """Replay only the opening quantity tests, not the buyer's alternatives."""
    sales,paid,tx,need,capacity,storers,weight,rare,unilateral,early,x,y=order
    x_alt,y_alt=other
    sell,take=gates(x,y,need,capacity)
    sell_alt,take_alt=gates(x_alt,y_alt,need,capacity)
    clear=sell&take
    loss_x=sell&~sell_alt
    loss_y=take&~take_alt
    # Compare identical terms and net delivery; an opening is not a
    # guarantee: the same buyer can revisit the seller in its own turn.
    exact_x=x-need>=sales/tx
    exact_y=capacity-y>=paid
    complete=exact_x&exact_y
    smaller_x=(x_alt-need<sales/tx)&complete
    smaller_y=(capacity-y_alt<paid)&complete
    masks=dict(value=clear,blocked=clear&(loss_x|loss_y),supply=clear&loss_x,room=clear&loss_y,
               both_limits=clear&loss_x&loss_y,storage=clear&storers,room_storage=clear&loss_y&storers,
               rare=clear&rare,room_rare=clear&rare&loss_y,exact=complete,
               smaller_x=smaller_x,smaller_y=smaller_y,smaller_both=smaller_x&smaller_y)
    values={'v_'+k:float(weight[index].sum()) for k,index in masks.items()}
    # Status of the quoting seller is *observed* here, never supplied
    # to the trading kernel. Eight joint strata, not independent effects.
    strata=storers.astype(np.int8)+2*unilateral+4*early
    for k,index in [('all',clear),('room',clear&loss_y),('supply',clear&loss_x)]:
        by=np.bincount(strata[index],weights=weight[index],minlength=8)
        values.update({f's_{k}_{j}':float(v) for j,v in enumerate(by)})
        if k!='supply':
            selected=index&rare
            subset=np.bincount(strata[selected],weights=weight[selected],minlength=8)
            values.update({f'r_{k}_{j}':float(v) for j,v in enumerate(subset)})
    return dict(observed=len(x),both=int(clear.sum()),**values,
                lost_supply=int((loss_x&clear).sum()),lost_room=int((loss_y&clear).sum()),
                lost_both=int((loss_x&loss_y&clear).sum()),
                gained=int((sell_alt&take_alt&~clear).sum()),
                sufficient=int(complete.sum()),short_x=int(smaller_x.sum()),
                short_y=int(smaller_y.sum()),short_both=int((smaller_x&smaller_y).sum()))


class _DirectEnd(Exception):
    pass


def visit(bench,ids,finish=True,tape=None):
    marks={}
    w=len(ids)
    def grab(name,b,actors):
        if name=='prepare':
            marks['ready']=b.pending[:w].get()
            marks['before']=b.memory[:w,1].get()
        if name=='trade0':
            marks['bought']=b.memory[:w,1].get()-marks.pop('before')
            marks['status']=b.status[0,actors].get()
            if tape is not None:
                rows=turn.collect(b.cp,b,actors,tape)
                marks['traces']=rows[rows[:,6]==0.]
                marks['image']=b.image[:w].reshape(w,101,100).copy()
                g.need(len(marks['traces'])==int(marks['status'][:,1].sum()),'Trace not complete')
            if not finish:
                raise _DirectEnd
    try:
        bench.visit(ids,grab,tape)
    except _DirectEnd:
        if finish:
            raise
    g.need(np.isfinite(marks['bought']).all() and marks['bought'].min()>=0 and
           marks['status'].min()>=0,'Incomplete direct purchase')
    return marks


def validate(book,ids,full):
    cp=book.cp
    statuses=book.status[:2 if full else 1,ids].get()
    top,fault,limit=map(int,book.top.get())
    g.need(fault==0 and 0<=top<=limit==len(book.events) and
           np.all(statuses>=0) and np.all(statuses[:,:,0]>=statuses[:,:,1]+statuses[:,:,2]) and
           top==int(statuses[:,:,1].sum()),'Unsettled sale')
    g.need(not cp.any(book.locks).item() and not cp.any(book.seen[ids]).item(),
           'Active buyer exposed to another or pending lock')
    g.need(bool(cp.isfinite(book.wallet).all().item()) and
           book.wallet.min().item()>=0,'Invalid balances')
    return 0 if not full else int(statuses[1,:,1].sum())


def amounts(book,indices):
    p,x,y=indices
    return book.wallet[p,x].get(),book.wallet[p,y].get()


def observations(book,rows,price):
    cp=book.cp
    p,x,y=(cp.asarray(rows[:,j].astype(I)) for j in (2,3,5))
    need=book.terms[p,0,x].get()
    store=book.terms[p,3,y]==11
    capacity=cp.where(store,book.terms[p,4,y],book.terms[p,0,y]).get()
    q,ratio,tx=rows[:,9],rows[:,10],rows[:,11]
    g.need((tx>0).all() and (q>0).all() and (ratio>0).all(),'Invalid trade')
    a,s=(cp.asarray(rows[:,j].astype(I)) for j in (0,4))
    g.need(bool(cp.all(book.links[a,s]==p).item()),'Invalid contact')
    unilateral=(book.back[a,s]<0).get()
    early=(book.rank[p]<book.rank[a]).get()
    return (p,x,y),(q,q*ratio,tx,need,capacity,store.get(),q*price[rows[:,3].astype(I)],
                    rows[:,5]<25,unilateral,early)


def summary(d,price):
    status=d['status']
    count=status[:,1]
    bought=d['bought']
    g.need(np.array_equal(count>0,bought.max(axis=1)>0),'Missing quantity')
    return dict(attempts=int(status[:,0].sum()),stale=int(status[:,2].sum()),
                buyers=int(np.count_nonzero(count)),direct=int(count.sum()),
                units=float(bought.sum()),value=float((bought*price).sum()))


def effect(before,after,price):
    change=after['status'][:,1]-before['status'][:,1]
    net=((after['bought']-before['bought'])*price).sum(axis=1)
    return dict(more=int((change>0).sum()),fewer=int((change<0).sum()),
                extra=int(change[change>0].sum()),missing=int(-change[change<0].sum()),
                gains=float(net[net>0].sum()),losses=float(-net[net<0].sum()))


def combine(marks):
    return {k:np.concatenate([z[k] for z in marks]) for k in ('ready','bought','status')}


class Branch:
    """Save only fields written by a truncated direct phase. Prefix receipts
    can only change at their old tails; the active prefix is never recopied.
    Keep one reversible book, not three permanent economies.
    """
    def __init__(self,book,ids):
        self.book=book
        self.ids=ids
        cp=book.cp
        self.wallet=book.wallet.copy()
        self.head=book.first.copy()
        self.tail=book.tail.copy()
        self.top=book.top.copy()
        self.prev=int(book.top[0].item())
        self.ends=self.tail[self.tail>=0]
        if len(self.ends):
            g.need(int(self.ends.max().item())<self.prev,'Bad previous tail')
        self.next=book.events.view(cp.int32).reshape(len(book.events),8)[:,7]
        g.need(bool(cp.all(self.next[self.ends]==-1).item()),'Invalid tail link')
        g.need(bool(cp.all(book.seen[ids]==-1).item()) and
               bool(cp.all(book.status[:,ids]==-10).item()),'Already served')
        self.seen=None

    def rewind(self):
        b=self.book
        b.wallet[:]=self.wallet
        b.first[:]=self.head
        b.tail[:]=self.tail
        b.top[:]=self.top
        self.next[self.ends]=-1
        b.status[:,self.ids]=-10
        b.seen[self.ids]=-1

    def check(self,full):
        b=self.book
        statuses=b.status[:2 if full else 1,self.ids].get()
        top,fault,limit=map(int,b.top.get())
        count=int(statuses[:,:,1].sum())
        g.need(fault==0 and self.prev<=top<=limit==len(b.events) and
               top-self.prev<=count and np.all(statuses>=0) and
               np.all(statuses[:,:,0]>=statuses[:,:,1]+statuses[:,:,2]),'Incomplete branch')
        seen=b.seen[self.ids].get()
        g.need(seen.min()>=0 and not b.cp.any(b.locks).item() and
               b.wallet.min().item()>=0 and b.cp.isfinite(b.wallet).all().item(),
               'Unfinished branch')
        if self.seen is None:
            self.seen=seen
        else:
            turn.exact('prior receipts',seen,self.seen)
        return int(statuses[1,:,1].sum()) if full else 0


def matched(book,links,who,step,tape,price,control=False,live=False):
    """Both truncated paths end before supply; neither can revise quotes.
    The final path finishes the narrow subgroups and can continue a real day.
    """
    g.need(1<=step<len(who),'Insufficient second wave')
    rank=first(who,links)
    ids=book.cp.asarray(who)
    parts=[ids[j:j+step] for j in range(0,len(ids),step)]
    if live:
        branch=Branch(book,ids)
        reset,check=branch.rewind,branch.check
    else:
        book.rank.set(rank)
        reset=book.reset
        def check(full):
            return validate(book,ids,full)

    reset()
    wide=visit(book,ids,False)
    check(False)
    reset()
    records=[]
    reverse=[]
    direct=[]
    incoming=[]
    for group in parts:
        # Logs are only needed for the limited-width direct phase. Recover
        # exact snapshot balances from the pre-settlement order packet.
        z=visit(book,group,False,tape)
        rows=z.pop('traces')
        idx,terms=observations(book,rows,price)
        a,s=(book.cp.asarray(rows[:,j].astype(I)) for j in (13,4))
        packet=z.pop('image')
        x=packet[a,s+1,idx[1]].get()
        y=packet[a,s+1,idx[2]].get()
        records.append((idx,(*terms,x,y),packet))
        direct.append(z)
    check(False)
    small=combine(direct)
    reset()
    full=[]
    for group,(idx,terms,opening) in zip(parts,records,strict=True):
        incoming.append(contrast(terms,amounts(book,idx)))
        z=visit(book,group,True,tape)
        rows=z.pop('traces')
        index,observed=observations(book,rows,price)
        a,s=(book.cp.asarray(rows[:,j].astype(I)) for j in (13,4))
        def extract(packet):
            return packet[a,s+1,index[1]].get(),packet[a,s+1,index[2]].get()
        reverse.append(contrast((*observed,*extract(z.pop('image'))),extract(opening)))
        full.append(z)
    inventory=check(True)
    base=combine(full)
    for result in (small,wide):
        turn.exact('opening requirements',base['ready'],result['ready'])
    first_pair=effect(full[0],direct[0],price)
    if control:
        for alt in (wide,small):
            for key in ('status','bought'):
                turn.exact('disjoint '+key,base[key],alt[key])
    return dict(people=len(who),subgroups=len(parts),step=step,order=g.sha(who),
                suppliers=len(np.unique(links[who])),inventory=inventory,
                full=summary(base,price),no_prior_stock=summary(small,price),
                wide=summary(wide,price),same_first=first_pair,
                effect_stock=effect(base,small,price),effect_together=effect(small,wide,price),
                gates={k:sum(t[k] for t in incoming[1:]) for k in incoming[0]},
                reversed_gates={k:sum(t[k] for t in reverse[1:]) for k in reverse[0]})


def trial(cp,mod,b,k,width,step,plan_seed,seed,groups,repeats,price,live):
    links,back=population.lift(b['links'],k,seed)
    cohorts=nests(links,plan_seed,width,step)
    long=[i for i,row in enumerate(cohorts) if len(row)>step]
    if not groups and live:
        groups=len(long)
    g.need(0<groups<=len(long) and groups<=512,'Too few or too many comparable cohorts')
    chosen=[long[j] for j in np.linspace(0,len(long)-1,groups,dtype=int)]
    turn.single.probe.clear(cp)
    book=turn.Book(cp,mod,b,links,back,cohorts,80 if live else 32)
    extra=step*10000*108+(width+step)*10100*8+550_000_000
    if live:
        extra+=len(links)*824
    if cp.cuda.runtime.memGetInfo()[0]<extra:
        raise MemoryError('Insufficient memory for the observation tape')
    tape=(cp.empty((step,10000,13),np.float64),cp.zeros(1,I),cp.empty((step,10000),I))
    control=matched(book,links,independent(links,cohorts[chosen[0]]),8,tape,price,True)
    data=[]
    totals=[]
    take=set(chosen)
    for t in range(repeats):
        served=0
        fixed=[]
        if live:
            book.reset()
            rank=np.empty(len(links),I)
            rank[np.concatenate(cohorts)]=np.arange(len(links),dtype=I)
            book.rank.set(rank)
        for j in (range(len(cohorts)) if live else chosen):
            who=cohorts[j]
            if j in take:
                result=matched(book,links,who,step,tape,price,live=live)
                result.update(group=j,trial=t,before=served if live else 0)
                data.append(result)
                if groups<=32 or j%16==0:
                    print(k,t,j,len(who),*[result[key]['direct'] for key in ('full','no_prior_stock','wide')],flush=True)
            else:
                ids=book.labels[j]
                for lo in range(0,len(ids),step):
                    fixed.append(visit(book,ids[lo:lo+step]))
            served+=len(who)
        if live:
            complete=book.validate()
            keep=[r for r in data if r['trial']==t]
            remaining=summary(combine(fixed),price) if fixed else None
            count=0 if remaining is None else remaining['direct']
            g.need(count+sum(r['full']['direct'] for r in keep)==complete['consumption']
                   and served==len(links),'Failed daily coverage')
            totals.append(dict(**complete,other=remaining))
    return dict(population=len(links),width=width,step=step,groups=groups,repeats=repeats,
                live=live,complete=totals,
                control=control,opportunities=len(long),members=sum(len(cohorts[j]) for j in long),
                links=g.sha(links),reverse=g.sha(back),rows=data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--copies',type=int,nargs='+',default=[10,100])
    parser.add_argument('--width',type=int,default=4096)
    parser.add_argument('--step',type=int,default=512)
    parser.add_argument('--groups',type=int,default=8,help='0: all splittable cohorts in a live day')
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--seed',type=int,default=2281)
    parser.add_argument('--live',action='store_true',help='Use consecutive G60/512 groups, not isolated mornings')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    if (opt.out.exists() or not 0<=opt.groups<=32 or not 1<=opt.repeats<=4 or
            (not opt.groups and (not opt.live or opt.width!=4096 or opt.step!=512 or opt.repeats>2)) or
            not 32<=opt.step<=512 or not opt.step<opt.width<=4096 or opt.width%opt.step or
            not set(opt.copies)<={10,100} or len(set(opt.copies))!=len(opt.copies)):
        parser.error('Choose bounded trials and an unused output name')
    if os.name=='nt' and not ctypes.WinDLL('kernel32').SetPriorityClass(ctypes.c_void_p(-1),64):
        raise RuntimeError('Cannot lower priority')
    tower._worker_setup(8)
    with tower.worker_lock(tower.ROOT/'tmp'/'tower.lock'),tower.AwakeGuard():
        import cupy as cp

        checks=tower.read(opt.checkpoint/'manifest.json')
        g.need(checks['config']['population']==turn.B and checks['width']==512 and checks['cycle']>=500,
               'Use a mature 10000-person G60 checkpoint')
        host=tower.memory_windows()
        if host and min(host.values())<9_000_000_000+max(opt.copies)*100_000_000:
            raise MemoryError('Insufficient memory for graph and GPU arrays')
        src=turn.program()
        mod=day.precise(cp,src)
        base=day.Kernels(cp,8,True,True)
        engine,ref=resident.Archive(cp).restore(opt.checkpoint,base)
        b=turn.seed(cp,ref,engine)
        price=engine.state.market.average_price.astype(float)
        g.need(price.shape==(100,) and np.isfinite(price).all() and price.min()>0,'Invalid opening price')
        del ref,engine
        doc=dict(schema=1,scope=__doc__,gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode(),
                 seed=opt.seed,simulation_seed=checks['config']['seed'],archive=checks['sha256'],day=checks['cycle'],
                 script=tower.digest(Path(__file__)),kernel=g.sha(src.encode()),
                 standard=base.sha256,priority=tower.priority(),price=g.sha(price),cases=[])
        for k in opt.copies:
            doc['cases'].append(trial(cp,mod,b,k,opt.width,opt.step,opt.seed+1,opt.seed,
                                      opt.groups,opt.repeats,price,opt.live))
        print(g.publish_local(opt.out,doc))


if __name__=='__main__':
    main()
