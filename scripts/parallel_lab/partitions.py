"""Offline: would sharding one economy across GPUs preserve locality?

Equal capacity partitions chosen from outgoing links only. The optional
weighted partition receives *past* trade counts. A later period of activity
is never part of fitting. Neither labels nor rankings are given to a person.
"""
import argparse
import os
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import step
from scripts.benchmark_price_search import priority, check_live
from scripts.parallel_lab.phenomena import receipts
from scripts.parallel_lab.scale_memory import graph_stats
from scripts.parallel_lab.screen import set_variant
from scripts.price_search_continuity import health


def arcs(links):
    a,s=np.nonzero(links>=0)
    return a,links[a,s]


def assign(n,x,y,m,rng,iterations):
    if not 1<=m<=n or len(x)!=len(y):
        raise ValueError("Invalid graph split")
    capacity=np.bincount(np.arange(n)%m,minlength=m)
    assignment=np.arange(n,dtype=np.int32)%m
    rng.shuffle(assignment)
    best=assignment.copy()
    lowest=int(np.sum(best[x]!=best[y]))
    # Balanced pair swaps: a move changes incident traffic in BOTH
    # directions, never the reach of either party. Verify any gain on
    # a full training count, not the simultaneous first-order estimate.
    keys=np.r_[x,y].astype(np.int64)
    peer=np.r_[y,x].astype(np.int64)
    for it in range(iterations):
        seen=np.bincount(keys*m+assignment[peer],minlength=n*m).reshape(n,m)
        current=seen[np.arange(n),assignment]
        proposal=assignment.copy()
        pairs=rng.permutation(m)
        for i,j in zip(pairs[::2],pairs[1::2]):
            a,b=np.flatnonzero(assignment==i),np.flatnonzero(assignment==j)
            dx=seen[a,j]-current[a]
            dy=seen[b,i]-current[b]
            left=np.lexsort((rng.random(len(a)),-dx))[:min(len(a),len(b))]
            right=np.lexsort((rng.random(len(b)),-dy))[:min(len(a),len(b))]
            selected=int(np.sum(dx[left]+dy[right]>0))
            if selected:
                count=max(1,selected//2)
                proposal[a[left[:count]]]=j
                proposal[b[right[:count]]]=i
        cost=int(np.sum(proposal[x]!=proposal[y]))
        if cost<lowest:
            best=proposal.copy()
            lowest=cost
        assignment=proposal
    if not np.array_equal(np.bincount(best,minlength=m),capacity):
        raise ValueError("Unbalanced memory")
    return best


def cut(mapping,x,y):
    # For each cross-device agreement, one remote seller authorises
    # at least one encounter; a bilateral agreement is counted once.
    m=int(mapping.max())+1
    busy=np.bincount(mapping[x],minlength=m)
    passive=np.bincount(mapping[y],minlength=m)
    cross=mapping[x]!=mapping[y]
    total=max(len(x),1)
    both=np.bincount(mapping[x]*m+mapping[y],minlength=m*m).reshape(m,m)
    return dict(observed=len(x),remote=int(cross.sum()),remote_fraction=float(cross.sum()/total),
                maximum_shopper_load=float(busy.max()*m/total),
                maximum_counter_load=float(passive.max()*m/total),
                maximum_link=int(np.max(np.where(np.eye(m,dtype=bool),0,both))),
                active_with_remote=int(np.unique(x[cross]).size))


def get_receipts(e):
    snap,offers=step(e,"optimized",8)
    sales=receipts(offers,e.config.trade_rounding_buffer)
    del e._price_attempts
    if hasattr(e,"_desk_calendar"):
        del e._desk_calendar,e._desk_receipts
    if len(sales)!=snap.accepted_trade_count or not check_live(e):
        raise ValueError("Incomplete accounting")
    health(e)
    return sales["actor"].copy(),sales["peer"].copy()


def study(base,args):
    e=load_checkpoint(base)
    c=e.config
    if not c.goods==c.active_acquaintances==c.acquaintances==c.demand_candidates==c.supply_candidates==100:
        raise ValueError("Missing alternatives")
    previous=get_receipts(e)
    links=e.state.friend_id.copy()
    active=arcs(links)
    current=[get_receipts(e) for _ in range(args.follow)]
    result=[]
    for devices in args.devices:
        for i in range(args.seeds):
            for mode,data,iterations in (("shuffle",active,0),("links",active,args.iterations),
                                         ("previous",previous,args.iterations)):
                mapping=assign(len(links),*data,devices,np.random.default_rng(args.seed+i),iterations)
                result.append(dict(devices=devices,mode=mode,seed=args.seed+i,
                                   links=cut(mapping,*active),previous=cut(mapping,*previous),
                                   following=[cut(mapping,*p) for p in current]))
    return dict(path=str(base),source=digest(base/"checkpoint_latest.npz"),population=c.population,
                first=e.cycle-args.follow+1,graph=graph_stats(links),results=result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoints",nargs="+",type=Path,required=True)
    parser.add_argument("--devices",type=int,nargs="+",default=[2,4,8])
    parser.add_argument("--seed",type=int,default=2282)
    parser.add_argument("--seeds",type=int,default=2)
    parser.add_argument("--iterations",type=int,default=12)
    parser.add_argument("--follow",type=int,default=3)
    args=parser.parse_args()
    if args.out.exists() or min(args.devices)<2 or max(args.devices)>32 or min(args.iterations,args.follow,args.seeds)<1:
        parser.error("Use a new report and at least two devices")
    _worker_setup(8)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    set_variant("lanes+deskserial16+ready+draw+daily+accounts+inbox")
    output=dict(scope=__doc__,script=digest(Path(__file__)),binary=digest(native_binary_path()),
                priority=priority(),iterations=args.iterations,arm="deskdaywalk16",panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            result=study(path,args)
            print(path,result["first"],len(result["results"]),flush=True)
            output["panels"].append(result)
            _atomic_write_json(args.out,output)


if __name__=="__main__":
    main()
