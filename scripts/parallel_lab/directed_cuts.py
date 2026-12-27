"""Cross-device traffic from an actual saved economy with private selections.

Offline only, R/Both. Device count is hypothetical. Fit a balanced partition
using at most the first observed date, never any of the later sales. Preserve
direction even if the initiating buyer was never in the supplier's own book.
Use the same observed transaction logs for all assignments.
"""
import argparse
from pathlib import Path
import json
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab import day, day_trial, dated_receipts, network, partitions, resident
from scripts.parallel_lab.phenomena import receipts, private_gain
from scripts.parallel_lab.resident_trial import clear


def split_statistics(orders, receipts, ranks):
    """Distribution of sequential owner decisions and repeated pairs, not
    the market's independent agents' price estimates or their utility."""
    a,p,x,y,inventory = receipts
    n = len(orders)
    if len(a)==0:
        raise ValueError("This test requires a trading day")
    key = (((a.astype(np.int64)*n+p)*100+x)*100+y)*2+inventory
    pairs,first,where,counts=np.unique(key,return_index=True,return_inverse=True,return_counts=True)
    freq=counts[where.ravel()]
    rare=(x<25)|(y<25)
    group = counts.argmax()
    j=first[group]
    own = a==a[j]
    segments = (key[own]==key[j])
    times = np.flatnonzero(segments)
    gap = np.diff(times)
    intervals = np.flatnonzero(own)[times]
    peer_count = int(np.unique(p[own]).size)
    extreme = dict(agent=int(a[j]),peer=int(p[j]),want=int(x[j]),pay=int(y[j]),
                   inventory=bool(inventory[j]),repeats=int(counts[group]),own=int(own.sum()),
                   adjacent=int(np.sum(gap==1)),median_gap=float(np.median(gap)) if gap.size else None,
                   distinct_peers=peer_count)
    if len(intervals)>=2:
        between=np.flatnonzero(own & (np.arange(len(a))>intervals[0]) &
                               (np.arange(len(a))<intervals[-1]) & (key!=key[j]))
        cross = between[(x[between]==y[j])&(y[between]==x[j])]
        extreme.update(other_steps=len(between),same_reverse=int(np.sum(p[cross]==p[j])),
                       different_reverse=int(np.sum(p[cross]!=p[j])),
                       other_clients=int(np.unique(p[between]).size))
    return dict(pairs=len(pairs), repeat10=int(np.sum(freq>=10)),
                repeat10_rare=int(np.sum((freq>=10)&rare)), rare=int(rare.sum()),
                same_pair_redundant_count=int(len(a)-len(pairs)),largest=extreme,
                buyer_median=float(np.median(ranks)))


def activity(links,back,owner,slot):
    """Distinguish a reciprocal link, an active pair and mutual initiation.

    Both sides exchange goods on every receipt. The direction here means
    which person initiated the visit, not the direction of a payment.
    """
    used=np.zeros_like(links,dtype=bool)
    used[owner,slot]=True
    if np.any(used & (links<0)):
        raise ValueError("Activity outside own address book")
    reciprocal=back>=0
    a,s=np.nonzero(reciprocal)
    called=used[a,s]
    other=used[links[a,s],back[a,s]]
    if np.sum(called^other)%2 or np.sum(called&other)%2:
        raise ValueError("Bad reverse address")
    unilateral=int(np.sum((links>=0)&~reciprocal))
    outsiders=int(np.sum(used&~reciprocal))
    both=int(np.sum(called&other))//2
    single=int(np.sum(called^other))//2
    if int(used.sum())!=2*both+single+outsiders:
        raise ValueError("Unbalanced contact activity")
    selected=links[used]
    incoming=np.bincount(selected,minlength=len(links))
    initiated=used.sum(1)
    known=back[owner,slot]>=0
    u,v=owner[known],slot[known]
    return dict(pairs_listed=len(a)//2, both_initiated=both, one_initiated=single,
                neither_initiated=len(a)//2-both-single,
                unilateral_listed=unilateral, unilateral_initiated=outsiders,
                active_outgoing=float(initiated.mean()), peak_incoming=int(incoming.max()),
                peak_outgoing=int(initiated.max()),
                trades_on_two_initiator_pairs=int(used[links[u,v],back[u,v]].sum()))


def prices(cp,dev):
    return tuple(cp.ascontiguousarray(dev.live[:,day.FIELDS.index(name)]).get()
                 for name in ("purchase_price","sales_price"))


def choice_cost(held, average, won):
    if not (np.isfinite(held).all() and np.isfinite(average).all()):
        raise ValueError("Non-finite private benefit")
    # Use only the person's own benefit units. This is not a forecast
    # of what the replacement would actually have earned tomorrow.
    ratio=np.divide(np.maximum(held,0),average,out=np.zeros_like(held),where=average>0)
    if np.any(ratio>1+1e-10):
        raise ValueError("Not the weakest relationship")
    result={}
    for source, mask in (("caller",won),("explore",~won)):
        r=ratio[mask]
        result[source]=dict(total=len(r),positive=int((held[mask]>0).sum()),
            fractions_over_1pct=int((r>.01).sum()), fractions_over_10pct=int((r>.1).sum()),
            average_relative=float(r.mean()) if r.size else None,
            p50_p95_p99=np.percentile(r,[50,95,99]).tolist() if r.size else None,
            max_relative=float(r.max(initial=0.)))
    return result


def verify_changes(e,dev,start,opening,before,rows,index,back,closed):
    a,p,x,y=[rows[field].astype(np.int64) for field in ("actor","peer","x","y")]
    n,k=start.shape
    changed=start!=e.state.friend_id
    if np.min(start)<0 or not np.all(changed.sum(1)==1):
        raise ValueError("Study only a full address book with one replacement")
    bid,ask=before
    take=np.where(rows["inventory"],np.minimum(bid[a,x],ask[a,x]),bid[a,x])
    paid=np.where(closed,e.state.purchase_price[p,y],bid[p,y])
    give=np.where(closed,e.state.sales_price[p,x],ask[p,x])
    owner_gain=take*rows["x_net"]-ask[a,y]*rows["y_gross"]
    passive_gain=paid*rows["y_net"]-give*rows["x_gross"]
    # Preserve within-address order: all receipts with an existing
    # counterparty precede OR follow the owner's active turn.
    own=opening*e.config.activity_discount
    reverse=back[a,index]
    present=reverse>=0
    early=present&~closed
    late=present&closed
    np.add.at(own,(p[early],reverse[early]),passive_gain[early])
    np.add.at(own,(a,index),owner_gain)
    np.add.at(own,(p[late],reverse[late]),passive_gain[late])
    # Each incoming nonmember is keyed on the caller's slot. This does
    # not impose a cap on how many visitors a seller can consider.
    visit=np.zeros_like(opening)
    external=~present
    np.add.at(visit,(a[external],index[external]),passive_gain[external])
    best=np.zeros(n)
    np.maximum.at(best,start.ravel(),visit.ravel())
    old=own[changed]
    np.testing.assert_allclose(own.min(1),old,rtol=2e-13,atol=1e-10)
    won=best>np.maximum(old,0.)
    retained=choice_cost(old,own.mean(1),won)
    newcomer=e.state.friend_id[changed]
    chosen=np.zeros(n)
    seen=external&(a==newcomer[p])
    np.add.at(chosen,p[seen],passive_gain[seen])
    np.testing.assert_allclose(chosen[won],best[won],rtol=2e-13,atol=1e-10)
    if not np.array_equal(dev.changes[:,1].get().astype(bool),won):
        raise ValueError("Nominee with different private benefit")
    own[changed]=np.where(won,best,0.)
    np.testing.assert_allclose(dev.score.get(),own,rtol=2e-13,atol=1e-10)
    return retained


def scan(cp, dev, e):
    start=e.state.friend_id.copy()
    before=prices(cp,dev)
    opening=dev.score.get()
    stock=e.state.stock.copy()
    speed=e.state.efficiency.copy()
    snap,clock=dev.step(e,full=False)
    e.state.purchase_price[:],e.state.sales_price[:]=prices(cp,dev)
    a,times=day_trial.journal(dev)
    rows=receipts(a,e.config.trade_rounding_buffer)
    closed,account=dated_receipts.verify(e,stock,speed,rows,dev.ordered,times)
    gain=private_gain(rows,before,e.state,closed)
    if len(a)!=clock["proposed"]+clock["stale"]:
        raise ValueError("Missing or repeated offer")
    hits=a[a[:,6]==0]
    if len(hits)!=snap.accepted_trade_count:
        raise ValueError("Lost receipts")
    # Journal order is per owner, already in stage and posting order for
    # every particular buyer. Compare only within-owner order here.
    actor,seller,slot,x,y,kind = (hits[:,i].astype(np.int32) for i in (0,2,4,3,5,1))
    if not np.array_equal(start[actor,slot],seller):
        raise ValueError("Nonlocal buyer")
    back=dev.back.get()
    external=back[actor,slot]<0
    benefits=verify_changes(e,dev,start,opening,before,rows,slot,back,closed)
    if int(external.sum())!=clock["directed_trades"]:
        raise ValueError("Wrong incoming-only classification")
    counts=np.bincount(actor,minlength=len(start))
    pair=split_statistics(start,(actor,seller,x,y,kind==1),counts)
    miss=a[a[:,6]==7]
    summary=dict(cycle=e.cycle,trades=len(hits),one_way=int(external.sum()),
                 stale=len(miss), peak=clock["peak"], repetition=pair,
                 private_gain=gain, verified=account, replaced=benefits,
                 activity=activity(start,back,actor,slot))
    return (actor,seller),external,(miss[:,0].astype(np.int32),miss[:,2].astype(np.int32)),summary


def assess(mapping, current):
    result=[]
    for xy,oneway,miss,_ in current:
        entry=partitions.cut(mapping,*xy)
        entry["one_way_crossings"]=int(np.sum((mapping[xy[0]]!=mapping[xy[1]]) & oneway))
        entry["stale_crossings"]=int(np.sum(mapping[miss[0]]!=mapping[miss[1]]))
        entry["peak_per_owner"]=int(np.bincount(xy[0][mapping[xy[0]]!=mapping[xy[1]]],
                                            minlength=len(mapping)).max())
        result.append(entry)
    return result


def study(cp, args, folder, report):
    info=json.loads((folder/"manifest.json").read_bytes())
    kernels=day.Kernels(cp,info["pages"],True,True,args.half)
    codec=resident.Archive(cp,args.half)
    e,dev=codec.restore(folder,kernels)
    n=e.config.population
    if not 100<n<=20000:
        raise ValueError("Trace memory for at most 20,000")
    dev.trace_limit=args.limit
    dev.trace=cp.empty((dev.width,args.limit,13),cp.float64)
    dev.tickets=cp.empty((dev.width,args.limit),cp.int32)
    previous=scan(cp,dev,e)
    links=e.state.friend_id.copy()
    active=partitions.arcs(links)
    current=[scan(cp,dev,e) for _ in range(args.follow)]
    panel=dict(source=info["sha256"], path=str(folder), population=n, graph=network.graph_stats(links),
               training=previous[-1], following=[s[-1] for s in current], splits=[])
    report["panels"].append(panel)
    for count in args.devices:
        for seed in args.seeds:
            for use,data,rounds in (("shuffle",active,0),("links",active,args.iterations),
                                    ("previous",previous[0],args.iterations)):
                mapping=partitions.assign(n,*data,count,np.random.default_rng(seed),rounds)
                check=assess(mapping,current)
                panel["splits"].append(dict(devices=count,seed=seed,mode=use,
                        address=partitions.cut(mapping,*active),following=check,
                        train=partitions.cut(mapping,*previous[0])))
        _atomic_write_json(args.out,report)
        print(n, info["cycle"], count, [round(np.mean([x["remote_fraction"]
                for x in s["following"]]),4) for s in panel["splits"][-3:]], flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--folders",type=Path,nargs="+",required=True)
    parser.add_argument("--seeds",type=int,nargs="+",default=[2282,2283])
    parser.add_argument("--follow",type=int,default=3)
    parser.add_argument("--iterations",type=int,default=12)
    parser.add_argument("--limit",type=int,default=10000)
    parser.add_argument("--devices",type=int,nargs="+",default=[2,4,8])
    parser.add_argument("--half",action="store_true")
    args=parser.parse_args()
    if (args.out.exists() or not 1<=args.follow<=8 or
            not 2<=min(args.devices)<=max(args.devices)<=32 or not 1<=args.limit<=10000):
        parser.error("Use a new report and verify partitions")
    _worker_setup(8)
    with AwakeGuard():
        import cupy as cp
        doc=dict(scope=__doc__, script=digest(Path(__file__)), binary=digest(native_binary_path()),
                 iterations=args.iterations, priority=priority(), half=args.half,
                 source=digest(Path(partitions.__file__)), panels=[])
        for folder in args.folders:
            clear(cp)
            study(cp,args,folder,doc)
        doc["complete"]=True
        _atomic_write_json(args.out,doc)


if __name__=="__main__":
    main()
