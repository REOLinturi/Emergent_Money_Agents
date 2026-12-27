"""Time complete CPU steps on lifted 100-good, 100-contact mature states.

This is not evidence about equilibrium or growth at a different scale.
Preserve slot and product histories, perturb the graph by an oriented lift
and then let contacts, production, prices, losses and all balances evolve.
No duplicate read-only history optimisation. Include a normal JSONL report
and optionally uncompressed checkpoints, but no performance credit for
skipping any active contact. One economy and one clock at a time.
"""
import argparse
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import shutil
import tempfile
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path, array_fields, resolve_field
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab.ensembles import memory_windows
from scripts.parallel_lab.field_trial import validate
from scripts.parallel_lab.phenomena import ARMS, observe
from scripts.parallel_lab.population import lift
from scripts.parallel_lab.screen import set_variant


def expand(e,r,seed,*,history_dir=None):
    """Reuse the source state in place to limit peak memory during setup."""
    c=e.config
    if not (c.goods==c.demand_candidates==c.supply_candidates==c.acquaintances==
            c.active_acquaintances==100) or not c.experimental_stock_f64 or c.population<=100:
        raise ValueError("Incompatible scale")
    if r<1 or c.population*r>100_000:
        raise ValueError("This host fixture is capped at 100k")
    original=e.state
    ids=original.friend_id
    plan,_=lift(ids,r,seed)
    names=[name for name,_ in array_fields(original)]
    if len(names)!=71:
        raise ValueError("Unexpected table set")
    # These are outputs of the previous turn, not new private data:
    # readdress agent ids to the same contact slot in the lifted graph.
    if not np.array_equal(original.trade.active_friend_id,
                           np.take_along_axis(ids,original.trade.active_friend_slot,1)):
        raise ValueError("Stale active ids in the source")
    original.trade.active_friend_id=np.take_along_axis(
        plan,np.tile(original.trade.active_friend_slot,(r,1)),axis=1)
    for name in ("trade.proposal_target_agent",):
        parent,attr=resolve_field(original,name)
        past=getattr(parent,attr)
        if np.any((past<-1)|(past>=len(ids))):
            raise ValueError("Invalid previous counterparty")
        matching=ids==past[:,None]
        valid=(past>=0)&matching.any(1)
        chosen=matching.argmax(1)
        x=np.tile(past,r)
        matched=np.tile(valid,r)
        x[matched]=plan[np.flatnonzero(matched),np.tile(chosen[valid],r)]
        # Some links were replaced after service, leave the same local
        # replica of that historical id. These fields are reset before use.
        offset=np.repeat(np.arange(r,dtype=np.int32)*len(ids),len(ids))
        old=(~matched)&(x>=0)
        x[old]+=offset[old]
        setattr(parent,attr,x)
    original.friend_id=plan
    extensive={"market.cost_of_spoilage_in_time","market.cost_of_tce_in_time",
                "market.periodic_spoilage","market.periodic_tce_cost",
                "market.produced_this_period","market.recent_production",
                "market.consumer_count","market.producer_count","market.retailer_count"}
    for name in names:
        if name in ("friend_id","trade.active_friend_id","trade.proposal_target_agent"):
            continue
        parent,attr=resolve_field(original,name)
        x=getattr(parent,attr)
        if name.startswith("market."):
            if name in extensive:
                x*=r
            elif name not in ("market.average_price","market.previous_elastic_need","market.elastic_need"):
                raise ValueError(name)
            continue
        if len(x)!=c.population:
            raise ValueError(name)
        if r!=1:
            shape=(r*len(x),*x.shape[1:])
            if history_dir is not None and name in ("friend_purchased","friend_sold","transparency"):
                block=np.memmap(Path(history_dir)/(name+".raw"),dtype=x.dtype,mode="w+",shape=shape)
            else:
                block=np.empty(shape,dtype=x.dtype)
            for i in range(r):
                block[len(x)*i:len(x)*(i+1)]=x
            setattr(parent,attr,block)
    for key in ("total_stock_previous","total_cost_of_tce_in_time","total_cost_of_spoilage_in_time","losers"):
        setattr(original.market,key,getattr(original.market,key)*r)
    result=SimulationEngine(replace(c,population=c.population*r),e.backend,original)
    result.cycle=e.cycle
    # Deliberately do not attach previous history of a different-sized world.
    return result


def check_state(e):
    s=e.state
    for name,x in array_fields(s):
        if not np.issubdtype(x.dtype,np.floating):
            continue
        for start in range(0,len(x),1024):
            if not np.isfinite(x[start:start+1024]).all():
                raise ValueError("Nonfinite "+name)
    if np.min(s.stock)<0. or np.any((s.role==11)&(s.purchase_price>s.sales_price+1.e-6)):
        raise ValueError("Invalid stock or merchant reservation")
    n=e.config.population
    if not np.array_equal(s.trade.active_friend_id,
                          np.take_along_axis(s.friend_id,s.trade.active_friend_slot,1)):
        raise ValueError("Stale active contacts")
    for lo in range(0,n,2048):
        links=np.sort(s.friend_id[lo:lo+2048],axis=1)
        if (np.max(links)>=n or np.min(links)<-1 or
                np.any(links==np.arange(lo,lo+len(links))[:,None]) or
                np.any((np.diff(links,axis=1)==0)&(links[:,1:]>=0))):
            raise ValueError("Invalid contact list")


def measure(e,args,temp):
    rows=[]
    check_state(e)
    with (temp/"metrics.jsonl").open("x",encoding="utf-8") as f:
        for i in range(args.steps+args.warm):
            save=i>=args.warm and args.save>0 and (i+1-args.warm)%args.save==0
            before=e.cycle
            start=perf_counter()
            snap=e.step()
            advanced=perf_counter()
            record=_metrics_payload(snap,e)
            f.write(json.dumps(record,allow_nan=False)+"\n")
            f.flush()
            shown=perf_counter()
            if save:
                save_checkpoint(e,temp,compressed=False)
            last=perf_counter()
            if e.cycle!=before+1:
                raise ValueError("Skipped cycle")
            validate(e,args.arm,args,snap)
            check_state(e)
            r=dict(**observe(e,snap,record),step=advanced-start,report=shown-advanced,
                   save=last-shown if save else 0.,wall=last-start,
                   contacts=int((e.state.friend_id>=0).sum()),count=int(snap.accepted_trade_count),
                   offers=int(snap.proposed_trade_count),counters=list(e._parallel_counter),
                   memory=memory_windows(),warm=i<args.warm)
            rows.append(r)
            print(e.config.population,e.cycle,r["count"],round(r["wall"],3),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoints",nargs="+",type=Path,required=True)
    parser.add_argument("--copies",nargs="+",type=int,required=True)
    parser.add_argument("--arm",choices=("deskdraw16books","deskday16"),default="deskdraw16books")
    parser.add_argument("--seed",type=int,default=2281)
    parser.add_argument("--steps",type=int,default=5)
    parser.add_argument("--warm",type=int,default=1)
    parser.add_argument("--save",type=int,default=5)
    parser.add_argument("--workers",type=int,choices=(1,2,4,8),default=8)
    args=parser.parse_args()
    if (args.out.exists() or min(args.copies)<1 or args.steps<1 or args.save<0 or args.warm<0
            or args.save and args.steps%args.save):
        parser.error("Use a new report and whole checkpoint periods")
    _worker_setup(args.workers)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    set_variant(ARMS[args.arm])
    d=dict(scope=__doc__,script=digest(Path(__file__)),binary=digest(native_binary_path()),
           priority=priority(),arm=args.arm,seed=args.seed,steps=args.steps,warm=args.warm,
           save=args.save,workers=args.workers,results=[])
    with AwakeGuard():
        for path in args.checkpoints:
            for copies in args.copies:
                gc.collect()
                e=load_checkpoint(path)
                source=digest(path/"checkpoint_latest.npz")
                wanted=sum(x.nbytes for _,x in array_fields(e.state))*copies
                available=memory_windows()
                if available and min(available.values())<wanted*1.35+3_000_000_000:
                    raise MemoryError(f"Leave safety margin for OS and services {available} vs {wanted}")
                if args.save and shutil.disk_usage("tmp").free<3*wanted+5_000_000_000:
                    raise RuntimeError("Need disk headroom")
                start=perf_counter()
                e=expand(e,copies,args.seed)
                setup=perf_counter()-start
                state_bytes=sum(x.nbytes for _,x in array_fields(e.state))
                init=memory_windows()
                with tempfile.TemporaryDirectory(dir="tmp") as work:
                    records=measure(e,args,Path(work))
                    written=(Path(work)/"checkpoint_latest.npz").stat().st_size if args.save else 0
                means={k:float(np.mean([r[k] for r in records if not r["warm"]]))
                       for k in ("wall","step","report","save","contacts","count","offers")}
                d["results"].append(dict(source=source,path=str(path),copies=copies,
                    population=e.config.population,setup=setup,state_bytes=state_bytes,
                    memory_pre=available,memory_start=init,checkpoint_bytes=written,
                    means=means,records=records))
                _atomic_write_json(args.out,d)
                del e


if __name__=="__main__":
    main()
