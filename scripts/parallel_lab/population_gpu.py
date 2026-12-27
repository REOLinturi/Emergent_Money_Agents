"""One inventory pass per person on the GPU; not a whole economic cycle.

All agents visit in exactly one private block. A seller stays passive for a
group, not the entire day; its stock and history carry across groups. No new
production, consumption, learning, renewal, or price changes. With --journal,
only immutable input rows are shared, never current balances or counters.
A lift of an observed state is a workload fixture and cannot demonstrate economic growth.
"""
import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab import population
from scripts.parallel_lab.inventory import KERNEL, VARIANTS, constants
from scripts.parallel_lab.shared_inventory import ordered, book, verified_layout, packet
from scripts.parallel_lab.private_nvrtc import options, precise

ASSEMBLE=Path(__file__).with_name("assemble.cu")
I=np.int32
F=np.float32


def inputs(e):
    s,c=e.state,e.config
    if not (c.goods==c.acquaintances==c.active_acquaintances==c.demand_candidates==c.supply_candidates==100):
        raise ValueError("This experiment always has 100 goods and 100 active friend slots")
    need=s.base_need+np.maximum(s.needs_level[:,None]-F(1),F(0))*s.market.elastic_need
    terms=np.stack([need,s.purchase_price,s.sales_price,s.role,s.stock_limit,s.recent_sales,
                    s.recent_purchases,s.recent_inventory_inflow,s.recent_production],axis=1).astype(F)
    if not (s.stock.dtype==np.float64 and s.transparency.dtype==s.friend_sold.dtype==F and
            np.isfinite(terms).all() and s.friend_id.dtype==I):
        raise ValueError("Expected fully precise stock and valid terms")
    return terms


def counters(terms,sales,rows,keys,back):
    for row in rows:
        a,_,p,x,s,y,code=map(int,row[:7])
        if code!=0:
            continue
        q,rate,tx,ty=row[9:]
        gift=q*rate
        terms[a,5,y]+=F(gift)
        terms[a,6,x]+=F(q)
        terms[a,7,x]+=F(q)
        terms[p,5,x]+=F(q/max(tx,float(F(1.e-6))))
        terms[p,6,y]+=F(gift)
        terms[p,7,y]+=F(gift)
        if sales is None:
            continue
        sales[keys[a],s,y]+=F(1)
        if back[a,s]>=0:
            sales[keys[p],back[a,s],x]+=F(1)


def journal_verify(before,after,events,offset,actor_links,receipts,k):
    """Match every incremental edge entry to its actual bilateral receipt.

    Event ids across different encounters are not an ordering. Each list must
    be in order and point to the last older event, not to another owner's list.
    """
    changed={}
    for row in receipts:
        a,_,p,x,s,y,code=map(int,row[:7])
        if code:
            continue
        changed.setdefault(a*k+s,[]).append(y)
        back=int(actor_links[a,s])
        if back>=0:
            changed.setdefault(p*k+back,[]).append(x)
    keys=np.flatnonzero(after.ravel()!=before.ravel())
    if not np.array_equal(keys,np.array(sorted(changed))) or len(events)!=sum(map(len,changed.values())):
        raise ValueError("Missing or fabricated historical update")
    written=np.zeros(len(events),bool)
    for edge,path in changed.items():
        node=int(after.flat[edge])
        for good in reversed(path):
            pos=node-offset-1
            if (not 0<=pos<len(events) or written[pos] or int(events[pos])&255!=good):
                raise ValueError("History entry assigned to a different owner or good")
            written[pos]=True
            node=int(events[pos])>>8
        if node!=int(before.flat[edge]):
            raise ValueError("History overwrote its predecessor")
    return len(events)


def history_opening(cp,wanted,base,heads,entries,cursor):
    """Decode the per-edge increment lists independently on the host."""
    values=base[wanted%len(base)].copy()
    addr=heads[cp.asarray(wanted)].get().ravel()
    result=values.reshape(-1,values.shape[-1])
    end=int(cursor[0])
    if end>len(entries):
        raise ValueError("History journal capacity exceeded")
    while np.any(addr):
        sel=np.flatnonzero(addr)
        at=addr[sel]
        if np.max(at)>end:
            raise ValueError("Bad history pointer")
        raw=entries[cp.asarray(at-1)].get()
        previous=raw>>8
        if (previous>=at).any():
            raise ValueError("Cycle in event log")
        result[sel,(raw&255).astype(int)]+=F(1)
        addr[sel]=previous
    return values


def allocate(cp,base,copies):
    # Copies occupy independent physical storage. No free gains from
    # sharing parameters or looking up the original state with id % n.
    x=cp.empty((copies*len(base),*base.shape[1:]),base.dtype)
    for i in range(copies):
        x[len(base)*i:len(base)*(i+1)].set(base)
    return x


def repeated(cp,e,work,copies,links,back,plan,capacity,kernels,repeats,*,exhaustive=1,journal=0):
    c=e.config
    s=e.state
    n,k,N=c.goods,c.acquaintances,len(links)
    width=max(map(len,plan))
    ids=np.concatenate(plan)
    const=constants(c)
    assemble,exchange=kernels
    free,total=cp.cuda.runtime.memGetInfo()
    need=(links.nbytes+back.nbytes+ids.nbytes+const.nbytes+
          copies*(work.nbytes+s.transparency.nbytes+s.friend_sold.nbytes+2*s.stock.nbytes)
          +12*N+4*N+width*(4*(9*n+k*(1+8*n))+16*n*(k+1)+4*n*k+112*capacity+8)+256)
    if journal:
        if N*journal>=2**32 or N*9*n>=2**31:
            raise ValueError("Address space exceeded")
        need+=(4*N*k+8*N*journal+4)-(copies-1)*(s.transparency.nbytes+s.friend_sold.nbytes)
    elif N*n*k>=2**31:
        raise ValueError("Use lifted journal for this population")
    if free < 1.08*need+650_000_000:
        raise MemoryError(f"Device too small for {N} owners (need {need} free {free})")
    if journal:
        tx=cp.asarray(s.transparency)
        history=cp.asarray(s.friend_sold)
        heads=cp.empty((N,k),np.uint32)
        posts=cp.empty(N*journal,np.uint64)
        cursor=cp.empty(1,np.uint32)
        history_in=(I(len(s.stock)),heads,posts)
        history_out=(heads,posts,cursor,np.uint32(len(posts)))
    else:
        tx=allocate(cp,s.transparency,copies)
        history=cp.empty((N,k,n),F)
        history_in=history_out=()
    firm=cp.empty((N,*work.shape[1:]),F)
    bank=cp.empty((N,n),np.float64)
    losses=cp.empty_like(bank)
    schedule=cp.asarray(ids)
    tied=cp.asarray(links)
    rev=cp.asarray(back)
    cfg=cp.asarray(const)
    slots=cp.empty(width*(9*n+k*(1+8*n)),F)
    images=cp.empty(width*n*(1+k),np.float64)
    stock=cp.empty_like(images)
    observed=cp.empty(width*k*n,F)
    lengths,paid=cp.empty(width,I),cp.empty(width,I)
    decisions=cp.empty((width,capacity,13),np.float64)
    small=cp.empty(1,np.float64)
    locks=cp.zeros(N,I)
    serial=cp.zeros(1,I)
    tickets=cp.empty((width,capacity),I)
    misses=cp.empty_like(tickets)
    status=cp.empty((N,3),I)
    used=cp.get_default_memory_pool().used_bytes()
    stream=cp.cuda.get_current_stream()
    boundaries=np.r_[0,np.cumsum(list(map(len,plan)))].tolist()
    jobs=[]
    sample=sorted({0,len(plan)//2,len(plan)-1,int(np.argmax(list(map(len,plan))))})
    for j,g in enumerate(plan):
        who=schedule[boundaries[j]:boundaries[j+1]]
        jobs.append(((len(g),k+1),(128,),(I(n),I(k),who,tied,rev,firm,tx,history,
                    F(c.initial_transparency),bank,slots,images,*history_in)))
    static=(cfg,slots,images,stock,observed,lengths,decisions,paid,small,locks,bank,serial,tickets,
            misses,I(65536),firm,history,rev,losses,status,*history_out)
    runs=[(jobs[j],(len(g),),(128,),(I(n),I(k),I(capacity),I(0),jobs[j][-1][2],*static))
          for j,g in enumerate(plan)]

    def reset():
        # Reset the independent benchmark repeats outside the pass time.
        # Keep no second full-day state on the device.
        if journal:
            heads.fill(0)
            cursor.fill(0)
        pairs=[(firm,work),(bank,s.stock)]
        if not journal:
            pairs.append((history,s.friend_sold))
        for arr,original in pairs:
            arr[:len(original)].set(original)
            for i in range(1,copies):
                arr[i*len(original):(i+1)*len(original)]=arr[:len(original)]
        losses.fill(0.)
        status.fill(-20)
        serial.fill(0)
        stream.synchronize()

    def audit(j):
        who=plan[j]
        size=len(who)
        serial.fill(0)
        assemble(*jobs[j])
        arrays=(who,const,slots[:size*(9*n+k*(1+8*n))].get(),images[:size*n*(1+k)].get())
        if j==0 and copies==1:
            original,_=packet(e,who)
            for x,y in zip(arrays,original):
                np.testing.assert_array_equal(x,y)
            del original
        # Audit only participating accounts here; check every balance in verify().
        parties=np.unique(np.r_[who,links[who].ravel()])
        parties=parties[parties>=0].astype(I)
        group=cp.asarray(parties)
        initial=bank[group].get()
        ids_here=np.searchsorted(parties,who).astype(I)
        peers=arrays[2].reshape(size,-1)[:,9*n:].reshape(size,k,1+8*n)[:,:,0]
        np.testing.assert_array_equal(peers,links[who])
        peers[:]=np.where(peers<0,-1,np.searchsorted(parties,peers))
        arrays=(ids_here,*arrays[1:])
        verified_layout(arrays,initial,n,k)
        expected=firm[group].get()
        if journal:
            before=heads.get()
            pos=int(cursor[0])
            private=history_opening(cp,who,s.friend_sold,heads,posts,cursor)
            quotes=arrays[2].reshape(size,-1)[:,9*n:].reshape(size,k,1+8*n)
            quoted=np.where(links[who,:,None]>=0,private,0.)
            np.testing.assert_array_equal(quotes[:,:,1+7*n:],quoted)
        else:
            changes=history[group].get()
        args=list(runs[j][-1])
        args[3]=I(1)
        exchange((size,),(128,),tuple(args))
        trace,waiting=ordered(lengths[:size].get(),paid[:size].get(),decisions[:size].get(),
                              tickets[:size].get(),int(serial[0]),misses[:size].get())
        after=bank[group].get()
        wallets=after[ids_here].copy()
        after[ids_here]=initial[ids_here]
        local=trace.copy()
        local[:,[0,2]]=np.searchsorted(parties,trace[:,[0,2]])
        np.testing.assert_array_equal(parties[local[:,[0,2]].astype(I)],trace[:,[0,2]])
        proof=book(arrays,initial,n,k,local,wallets,after,exhaustive=exhaustive)
        for record in proof["oracle"]:
            record["id"]=int(parties[record["id"]])
        counters(expected,None if journal else changes,local,range(len(parties)),back[parties])
        np.testing.assert_array_equal(firm[group].get(),expected)
        if journal:
            end=int(cursor[0])
            if end>len(posts):
                raise ValueError("Counter log exceeded allocation")
            proof["verified_posts"]=journal_verify(before,heads.get(),posts[pos:end].get(),
                                                    pos,back,trace,k)
        else:
            np.testing.assert_array_equal(history[group].get(),changes)
        return dict(group=j,buyers=size,parties=len(parties),**waiting,**proof)

    def verify():
        x=status.get()
        if np.any(x<0) or (x[:,0]<x[:,1]+x[:,2]).any() or locks.any().item():
            raise ValueError(f"Unfinished group, abort the entire pass ({x.min()})")
        now=bank.get()
        cost=losses.get()
        if not np.isfinite(now).all() or np.min(now)<0. or not np.isfinite(cost).all() or np.min(cost)<0.:
            raise ValueError("Bad balances or friction")
        # Range-dependent account, by good; no cancellation across goods.
        start=np.tile(s.stock,(copies,1))
        net=start-now
        error=net.sum(axis=0)-cost.sum(axis=0)
        allowance=1.e-9*np.maximum(1.,np.abs(net).sum(axis=0))+2.e-13*start.sum(axis=0)
        if np.any(np.abs(error)>allowance):
            raise ValueError(f"Unbalanced trade {np.max(abs(error)/allowance)}")
        attempts=x[:,0]
        used_posts=int(cursor[0]) if journal else 0
        if journal and (used_posts>len(posts) or not x[:,1].sum()<=used_posts<=2*x[:,1].sum()):
            raise ValueError("History capacity or accounting error")
        return dict(posts=used_posts,total_attempts=int(attempts.sum()),sales=int(x[:,1].sum()),stale=int(x[:,2].sum()),
                    max_attempts=int(attempts.max()),nonshoppers=int(np.sum(attempts==0)),
                    sum_group_slowest=int(np.maximum.reduceat(attempts[ids],boundaries[:-1]).sum()),
                    lost=float(cost.sum()),max_residual=float(abs(error).max()),
                    max_share=float(np.max(abs(error)/allowance)),
                    balance_sha=hashlib.sha256(now).hexdigest())

    reset()
    proofs=[]
    for j,(job,blocks,threads,args) in enumerate(runs):
        if j in sample:
            proofs.append(audit(j))
        else:
            assemble(*job)
            exchange(blocks,threads,args)
    checked=verify()
    clock=[]
    for _ in range(repeats):
        t0=perf_counter()
        reset()
        t=perf_counter()
        for job,blocks,threads,args in runs:
            assemble(*job)
            exchange(blocks,threads,args)
        stream.synchronize()
        elapsed=perf_counter()-t
        clock.append(dict(seconds=elapsed,reset_seconds=t-t0,**verify()))
    return dict(allocated=int(used),estimate=int(need),free_initial=int(free),physical=int(total),
                checked=checked,proofs=proofs,timings=clock,median=median(q["seconds"] for q in clock))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--checkpoints",nargs="+",type=Path,required=True)
    parser.add_argument("--copies",nargs="+",type=int,default=[1])
    parser.add_argument("--policies",nargs="+",choices=("colour","precedence"),default=["colour","precedence"])
    parser.add_argument("--seed",type=int,default=2281)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--capacity",type=int,default=3072)
    parser.add_argument("--fold",action="store_true",help="Repeat base colouring for dense control")
    parser.add_argument("--journal",type=int,default=0,help="Entries/person in lifted workload; 0=dense")
    parser.add_argument("--width",type=int,default=2048)
    parser.add_argument("--variant",choices=list(VARIANTS),default="delta")
    parser.add_argument("--exhaustive",type=int,default=1)
    args=parser.parse_args()
    if (args.out.exists() or not 1<=args.capacity<=8192 or args.repeats<1 or args.exhaustive<0 or
            not 1<=min(args.copies)<=max(args.copies)<=(100 if args.journal else 10)
            or args.journal<0 or not 1<=args.width<=8192 or ((args.journal or args.fold) and args.policies!=["colour"]) or args.variant=="clock" or
            len(set(args.copies))!=len(args.copies) or len(set(args.policies))!=len(args.policies)):
        parser.error("Use valid replay settings and a fresh destination")
    _worker_setup(8)
    import cupy as cp
    src=(f"#define LIFT_JOURNAL {int(bool(args.journal))}\n#define SHARED_COUNTER 1\n#define INVENTORY_PASS 1\n"+VARIANTS[args.variant]+
         KERNEL.read_text(encoding="utf-8")+"\n"+ASSEMBLE.read_text(encoding="utf-8"))
    mod=precise(cp,src)
    kernels=[mod.get_function(key) for key in ("assemble","inventory")]
    hardware=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    report=dict(scope=__doc__,device=hardware["name"].decode(),multiprocessors=int(hardware["multiProcessorCount"]),
                physical_gpus=cp.cuda.runtime.getDeviceCount(),script=digest(Path(__file__)),
                graph=digest(Path(population.__file__)),kernel=hashlib.sha256(src.encode()).hexdigest(),
                folded=bool(args.fold or args.journal),journal_budget=args.journal,variant=args.variant,seed=args.seed,capacity=args.capacity,width=args.width,compile=options(cp),
                priority=priority(),rows=[])
    with AwakeGuard():
        for path in args.checkpoints:
            e=load_checkpoint(path)
            source=digest(path/"checkpoint_latest.npz")
            work=inputs(e)
            for i,copies in enumerate(args.copies):
                begin=perf_counter()
                links,back=population.lift(e.state.friend_id,copies,args.seed)
                build=perf_counter()-begin
                for policy in args.policies[::1 if i%2==0 else -1]:
                    begin=perf_counter()
                    if args.journal or args.fold:
                        plan,graph=population.lift_groups(e.state.friend_id,links,args.seed+1,args.width)
                    else:
                        plan,graph=population.batches(links,back,policy,args.seed+1,args.width)
                    schedule=perf_counter()-begin
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
                    print(path,copies,policy,len(links),len(plan),graph["mean"],graph["peak"],flush=True)
                    trial=repeated(cp,e,work,copies,links,back,plan,args.capacity,kernels,
                                   args.repeats,exhaustive=args.exhaustive,journal=args.journal)
                    report["rows"].append(dict(path=str(path),source=source,start=e.cycle,
                        config=asdict(e.config),population=len(links),copies=copies,
                        construction=build,partition=schedule,policy=policy,graph=graph,**trial))
                    print(policy,trial["median"],trial["checked"]["sales"],trial["allocated"],flush=True)
                    _atomic_write_json(args.out,report)
            del e


if __name__=="__main__":
    main()
