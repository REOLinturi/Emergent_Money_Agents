"""CUDA private baskets with one authoritative stock per direct seller.

A stock-only experiment on a common opening. Prices and contacts are fixed
for this one quotation session. The actor owns its budget, and cannot be a
passive account. There is no consumption, production, link renewal, price
learning or market clearing. The host replays each receipt in serial order
and rechecks both reservations, delivery bounds and both material accounts.
These trials say nothing by themselves about an economy's long-run behaviour.
"""
import argparse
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
from scripts.parallel_lab.inventory import KERNEL, VARIANTS, constants, schema
from scripts.parallel_lab.private_nvrtc import options, precise
from scripts.parallel_lab import local_replay

EPS=float(np.float32(1.e-6))


def choose(links, order, width):
    """No direct active-active edges. Do not select by demand, trades or skill."""
    taken=np.zeros(len(links),bool)
    waiting=np.zeros_like(taken)
    if width<=0 or len(order)!=len(links) or not np.array_equal(np.sort(order),np.arange(len(links))):
        raise ValueError("Invalid candidate permutation or group size")
    for a in order:
        if waiting[a]:
            continue
        row=links[a]
        peers=row[row>=0]
        if np.any(taken[peers]):
            continue
        taken[a]=True
        waiting[peers]=True
        if taken.sum()==width:
            break
    return np.flatnonzero(taken).astype(np.int32)


def packet(engine, ids):
    c,s=engine.config,engine.state
    cfg=constants(c)
    n,k=c.goods,c.acquaintances
    if n!=100 or k!=100 or (c.demand_candidates,c.supply_candidates)!=(100,100):
        raise ValueError("Expected complete 100/100 choice")
    links=s.friend_id
    need=s.base_need+np.maximum(s.needs_level[:,None]-np.float32(1),np.float32(0))*s.market.elastic_need
    info=np.zeros((len(ids),9*n+k*(1+8*n)),np.float32)
    image=np.zeros((len(ids),1+k,n),np.float64)
    shared=np.ascontiguousarray(s.stock,dtype=np.float64)
    fields=(need,s.purchase_price,s.sales_price,s.role,s.stock_limit)
    for i,a in enumerate(ids):
        row=info[i]
        row[:9*n].reshape(9,n)[:]=[need[a],np.minimum(s.purchase_price[a],s.sales_price[a]),
             s.sales_price[a],s.role[a],s.stock_limit[a],s.recent_sales[a],
             s.recent_purchases[a],s.recent_inventory_inflow[a],s.recent_production[a]]
        image[i,0]=shared[a]
        peers=links[a]
        valid=peers>=0
        recipients=peers[valid]
        if len(np.unique(recipients))!=len(recipients) or np.any(np.isin(recipients,ids)):
            raise ValueError("Missing or duplicate physical counterparty")
        data=row[9*n:].reshape(k,1+8*n)
        data[:,0]=peers
        others=data[:,1:].reshape(k,8,n)
        for j,field in enumerate(fields):
            others[valid,j]=field[recipients]
        image[i,1:][valid]=shared[recipients]
        others[:,5]=s.transparency[a]
        others[:,6]=c.initial_transparency
        others[:,7]=s.friend_sold[a]
        match,back=np.nonzero(links[recipients]==a)
        others[np.flatnonzero(valid)[match],6]=s.transparency[recipients[match],back]
    return (ids,cfg,info.ravel(),image.ravel()),shared


def scarce(count=48, stock=10.):
    """A buyer can pay in y, needs x. Only one seller has any x."""
    n,k=2,1
    ids=np.arange(count,dtype=np.int32)
    cfg=np.array([4.,1.,1.,1.,0.,.05,.25])
    # Need, bid, ask, role, limit, sold, bought, in, production.
    mine=[[1.,1.],[2.,1.],[2.,1.],[11.,11.],[30.,30.]] + [[0.,0.]]*4
    peer=[[1.,1.],[1.,2.],[1.,2.],[11.,11.],[10.,2000.],[1.,1.],[1.,1.],[0.,0.]]
    info=np.tile([*np.ravel(mine),count,*np.ravel(peer)],count).astype(np.float32)
    image=np.tile(np.array([0.,40.,stock,0.]),count)
    shared=np.array([[0.,40.]]*count+[[stock,0.]])
    return (ids,cfg,info,image),shared


def verified_layout(arrays,stock,n,k):
    schema(*arrays,n,k)
    ids,cfg,info,opening=arrays
    if (stock.ndim!=2 or stock.shape[1]!=n or stock.dtype!=np.float64 or not stock.flags.c_contiguous
            or not np.isfinite(stock).all() or np.min(stock)<0. or np.any(ids>=len(stock))):
        raise ValueError("Invalid common balance matrix")
    images=opening.reshape(len(ids),k+1,n)
    np.testing.assert_array_equal(stock[ids],images[:,0])
    peers=info.reshape(len(ids),-1)[:,9*n:].reshape(len(ids),k,1+8*n)[:,:,0]
    known=peers[peers>=0]
    if (np.any(peers!=peers.astype(int)) or np.any(known>=len(stock)) or np.any(peers< -1)
            or np.any(np.isin(known,ids)) or any(np.unique(q[q>=0]).size!=np.sum(q>=0) for q in peers)):
        raise ValueError("An owner cannot be a seller, nor can a store have two names")
    np.testing.assert_array_equal(stock[known.astype(int)],images[:,1:][peers>=0])
    return dict(potential=int(len(known)),sellers=int(len(np.unique(known))),
                most_shared=int(np.max(np.bincount(known.astype(int)),initial=0)))


def ordered(sizes,accepted,log,tickets,issued,blocked):
    if (not len(sizes) or np.any(sizes<0) or np.any(sizes>log.shape[1]) or
            issued!=sizes.sum() or len(accepted)!=len(sizes)):
        raise ValueError(f"Bad ticket count, capacity, lock or arithmetic failure: {sizes.min()}")
    written=np.arange(log.shape[1])[None,:]<sizes[:,None]
    keys=tickets[written]
    if (not np.array_equal(np.sort(keys),np.arange(issued)) or
            any(np.any(np.diff(tickets[i,:v])<=0) for i,v in enumerate(sizes))):
        raise ValueError("Missing, duplicate or reordered receipt")
    if not np.array_equal(accepted,np.sum(written & (log[:,:,6]==0),axis=1)):
        raise ValueError("Payment count disagrees with log")
    events=log[written][np.argsort(keys)]
    waited=blocked[written]
    return events,dict(blocked=int((waited>0).sum()),retries=int(waited.sum()),worst=int(waited.max(initial=0)))


def book(arrays, initial, n, k, events, wallets, remaining, *, exhaustive=0):
    """Independent host side reconstruction, including stale, unfilled quotes."""
    ids,cfg,info,image=arrays
    market=info.reshape(len(ids),-1)
    actor=market[:,:9*n].reshape(-1,9,n)
    quoted=market[:,9*n:].reshape(len(ids),k,1+n*8)
    terms=quoted[:,:,1:].reshape(-1,k,8,n)
    state=initial.copy()
    by_id={int(a):i for i,a in enumerate(ids)}
    gross_loss=np.zeros(n)
    used={}
    shared=stale=done=0
    if not np.isfinite(events).all() or events.ndim!=2 or events.shape[1]!=13:
        raise ValueError("Bad ticket payload")
    after=np.zeros((len(events),2)) if exhaustive else None
    for j,row in enumerate(events):
        a,stage,p,x,s,y,code=map(int,row[:7])
        if (a not in by_id or stage!=1 or not 0<=s<k or x==y or min(x,y)<0 or max(x,y)>=n
                or p<0 or int(quoted[by_id[a],s,0])!=p or not np.array_equal(row[:7],[a,stage,p,x,s,y,code])):
            raise ValueError("Not a direct encounter")
        i=by_id[a]
        me,peer=actor[i],terms[i,s]
        score,target,q,rate,tx,ty=map(float,row[7:])
        if not (score>0 and target>0 and 0<tx<=1 and 0<ty<=1 and
                tx==peer[5,x] and ty==peer[6,y]):
            raise ValueError("Invalid quote")
        limit=np.float32(EPS)
        surplus=peer[1,y]/max(peer[2,x],limit)*peer[5,x]
        surplus-=me[2,y]/max(me[1,x]*peer[6,y],limit)
        surplus*=me[3,y]
        surplus*=peer[3,x]
        if me[3,x]==12:
            surplus/=np.float32(2)
        if score!=float(surplus):
            raise ValueError("Incorrect private utility score")
        need=float(peer[0,x])
        cap=peer[4,y] if peer[3,y]==11 else peer[0,y]
        offer=state[p,x]
        here=state[p,y]
        if not offer>float(peer[0,x]+np.float32(1)) or not here<float(cap-np.float32(1)):
            if code!=7 or q!=offer or rate!=here:
                raise ValueError("Trade on unavailable stock or unexpected stale gate")
            if exhaustive:
                after[j]=offer,here
            stale+=1
            continue
        if code==7:
            raise ValueError("Discarded a valid live gate")
        if state[a,y]<=float(me[0,y]+np.float32(1)):
            raise ValueError("No payment")
        expected=(float(peer[2,x])/max(float(peer[1,y])*tx,EPS) +
                  (float(me[1,x])*ty)/max(float(me[2,y]),EPS))/2.
        if rate!=expected:
            raise ValueError("Invalid bilateral price")
        size=(state[a,y]-float(me[0,y]))*ty/max(rate,EPS)
        reason=0
        if size<=cfg[5]:
            reason=1
        else:
            size=min(size,target,(offer-need)*tx)
            if size<=cfg[5]:
                reason=2
            else:
                size=min(size,(float(cap)-here)/max(rate,EPS))
                if size<=cfg[5]:
                    reason=3 if peer[3,y]==11 else 4
                else:
                    size=float(np.float32(size-cfg[6]))
                    if size<cfg[5]:
                        reason=5
        if code!=reason or q!=size:
            raise ValueError(f"Invalid fresh decision {code,q} != {reason,size}")
        if code:
            continue
        gift=q*rate
        debited=gift/ty
        supplied=q/tx
        if (q<=0. or gift<=0. or debited>state[a,y] or supplied>state[p,x] or
                float(me[1,x])*q < (1.-1.e-5)*float(me[2,y])*debited or
                float(peer[1,y])*gift < (1.-1.e-5)*float(peer[2,x])*supplied):
            raise ValueError("Overdraft or private loss")
        state[a,x]+=q
        state[a,y]-=debited
        state[p,x]-=supplied
        state[p,y]+=gift
        if exhaustive:
            after[j]=state[p,x],state[p,y]
        gross_loss[x]+=supplied-q
        gross_loss[y]+=debited-gift
        if p in used and used[p]!=a:
            shared+=1
        used[p]=a
        done+=1
    np.testing.assert_array_equal(wallets,state[ids])
    observed=remaining.copy()
    np.testing.assert_array_equal(remaining[ids],initial[ids])
    observed[ids]=wallets
    if np.min(observed)<0:
        raise ValueError("Negative stock")
    np.testing.assert_array_equal(observed,state)
    # Long double need not exceed f64 on Windows; use per-product scale.
    remainder=(initial-observed).sum(axis=0)-gross_loss
    budget=np.maximum(1.,np.abs(initial-observed).sum(axis=0))*1.e-10+np.finfo(float).eps*32*initial.sum(axis=0)
    if np.any(np.abs(remainder)>budget):
        raise ValueError("Conservation outside rounding bounds")
    oracle=[]
    if exhaustive:
        indices=range(len(ids)) if exhaustive>=len(ids) else np.arange(exhaustive)*len(ids)//exhaustive
        oracle=local_replay.verify(arrays,n,k,events,after,indices)
    return dict(oracle=oracle,receipts=len(events),stale=stale,sales=done,serving=len(used),other_owner=shared,
                max_residual=float(abs(remainder).max()),physical_cost=float(gross_loss.sum()),
                hash=hashlib.sha256(events.tobytes()).hexdigest())


def cross(cp,kernel,arrays,initial,n,k,capacity,repeats,*,spins=16384,exhaustive=0):
    coverage=verified_layout(arrays,initial,n,k)
    ids=arrays[0]
    m=len(ids)
    required=sum(x.nbytes for x in arrays)+initial.nbytes*2+m*(k*n*4+(k+1)*n*8+capacity*144)
    cp.get_default_memory_pool().free_all_blocks()
    if cp.cuda.runtime.memGetInfo()[0]<required*1.1+256_000_000:
        raise MemoryError("Not enough device memory for audit")
    fields=[cp.asarray(x) for x in arrays]
    stock=cp.empty_like(fields[-1])
    start=cp.asarray(initial)
    balances=cp.empty_like(start)
    observations=cp.empty(m*k*n,np.float32)
    counts=cp.empty(m,np.int32)
    paid=cp.empty(m,np.int32)
    decisions=cp.empty((m,capacity,13),np.float64)
    small=cp.empty(1,np.float64)
    locks=cp.zeros(len(initial),np.int32)
    serial=cp.zeros(1,np.int32)
    tickets=cp.empty((m,capacity),np.int32)
    misses=cp.empty_like(tickets)
    def run(audit):
        balances[:]=start
        serial.fill(0)
        cp.cuda.get_current_stream().synchronize()
        t=perf_counter()
        kernel((m,),(128,),(np.int32(n),np.int32(k),np.int32(capacity),np.int32(audit),
                *fields,stock,observations,counts,decisions,paid,small,locks,balances,serial,
                tickets,misses,np.int32(spins)))
        cp.cuda.get_current_stream().synchronize()
        elapsed=perf_counter()-t
        if locks.any().item() or int(counts.min())<0:
            raise ValueError(f"Unfinished session, abort entire group: {int(counts.min())}")
        item=dict(seconds=elapsed,sales=int(paid.sum()),attempts_including_stale=int(counts.sum()))
        if audit:
            events,block=ordered(counts.get(),paid.get(),decisions.get(),tickets.get(),int(serial[0]),misses.get())
            wallets=stock.reshape(m,k+1,n)[:,0].get()
            proof=book(arrays,initial,n,k,events,wallets,balances.get(),exhaustive=exhaustive)
            if proof["sales"]!=item["sales"]:
                raise ValueError("Unexpected settlement count")
            item.update(**proof,**block)
        return item
    audited=[run(1) for _ in range(2)]
    if not repeats:
        return dict(coverage=coverage,audited=audited)
    # The untraced mode also uses the same lock, keys and complete balance
    # updates. Its scheduling may differ. Do not mix the two times.
    run(0)
    data=[run(0) for _ in range(repeats)]
    return dict(coverage=coverage,audited=audited,resident=data,
                median=median(z["seconds"] for z in data),
                per_owner=median(z["seconds"] for z in data)/m)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    parser.add_argument("--groups",nargs="+",type=int,default=[16,64,256])
    parser.add_argument("--variants",nargs="+",choices=VARIANTS,default=["base","both"])
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--seed",type=int,default=2203)
    parser.add_argument("--exhaustive",type=int,default=0,
                        help="Also exhaustively replay a fixed, equally spaced sample of owners per session.")
    parser.add_argument("--capacity",type=int,default=2048)
    args=parser.parse_args()
    if (args.out.exists() or args.exhaustive<0 or not 1<=args.capacity<=4096 or args.repeats<0
            or any(not 1<=w<=1024 for w in args.groups) or len(set(args.groups))!=len(args.groups)):
        parser.error("Choose valid capacity, repetitions, group sizes and a fresh destination")
    _worker_setup(8)
    import cupy as cp
    src=KERNEL.read_text(encoding="utf-8")
    report=dict(scope=__doc__,oracle=digest(Path(local_replay.__file__)),exhaustive=args.exhaustive,
                device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
                script=digest(Path(__file__)),kernel=digest(KERNEL),compile=options(cp),
                priorities=priority(),seed=args.seed,capacity=args.capacity,requested_groups=args.groups,
                checks={},results=[])
    with AwakeGuard():
        modules={key:precise(cp,"#define SHARED_COUNTER 1\n"+VARIANTS[key]+src) for key in args.variants}
        kernels={key:module.get_function("inventory") for key,module in modules.items()}
        for key,kernel in kernels.items():
            report["checks"][key]=[]
            for size in (1,2,48,128):
                values,initial=scarce(size)
                d=cross(cp,kernel,values,initial,2,1,16,0,exhaustive=size)
                for audit in d["audited"]:
                    if audit["sales"]!=1 or audit["stale"]!=size-1:
                        raise ValueError("More than one sale of the last available lot")
                report["checks"][key].append(d)
            try:
                values,initial=scarce()
                cross(cp,kernel,values,initial,2,1,16,0,spins=1)
            except ValueError as exc:
                if "abort entire group: -3" not in str(exc):
                    raise
                report["checks"][key].append(dict(abort="bounded retry"))
            else:
                report["checks"][key].append(dict(abort="hardware did not overlap"))
        _atomic_write_json(args.out,report)
        for path in args.checkpoints:
            e=load_checkpoint(path)
            order=np.random.default_rng(args.seed).permutation(e.config.population)
            for width in sorted(args.groups):
                ids=choose(e.state.friend_id,order,width)
                arrays,global_stock=packet(e,ids)
                row=dict(path=str(path),source=digest(path/"checkpoint_latest.npz"),ids=ids.tolist(),
                         request=width,actual=len(ids),variants={})
                for key,kernel in kernels.items():
                    result=cross(cp,kernel,arrays,global_stock,e.config.goods,e.config.acquaintances,
                                 args.capacity,args.repeats,exhaustive=args.exhaustive)
                    row["variants"][key]=result
                    print(path.name,width,len(ids),key,result.get("median"),[
                        (a["sales"],a["stale"],a["blocked"]) for a in result["audited"]],flush=True)
                report["results"].append(row)
                _atomic_write_json(args.out,report)
            del e


if __name__=="__main__":
    main()
