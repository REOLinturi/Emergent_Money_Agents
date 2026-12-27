"""Time alternative markets, always resetting to the same input before each turn.

Unlike screen.py this permits different decisions. Clock includes one complete
step and excludes cloning, audits and file I/O. Report private outcomes,
throughput per trade and the order-balanced time ratio together.
"""
import argparse
from dataclasses import asdict
import os
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_basket_production import clone
from scripts.benchmark_price_search import check_live,priority
from scripts.parallel_lab.live_edges import GPU
from scripts.parallel_lab.phenomena import ARMS, observe
from scripts.parallel_lab.screen import set_variant, summary
from scripts.parallel_lab.workers import state_id
from scripts.price_search_continuity import health

OPTIONS = {**ARMS,"gpusigns":GPU}


def time_one(source, tag, workers, check):
    set_variant(OPTIONS[tag])
    engine = clone(source)
    cpu = process_time()
    start = perf_counter()
    snap = engine.step()
    elapsed = perf_counter()-start
    work = process_time()-cpu
    if not check_live(engine) or engine._native_basket_execution["rayon_workers"]!=workers:
        raise ValueError("Unexpected fallback")
    result = dict(step=elapsed,cpu=work,work_per_s=work/elapsed,proposed=snap.proposed_trade_count,
                  attempted_per_second=snap.proposed_trade_count/elapsed,
                  traded_per_second=snap.accepted_trade_count/elapsed,**observe(engine,snap))
    health(engine)
    c = engine.config
    if tag.startswith("desk"):
        d = engine._parallel_counter
        if getattr(engine, "_desk_daily",False)!=("+daily" in OPTIONS[tag]):
            raise ValueError("Unexpected daily order")
        if (tuple(getattr(engine, "_desk_options", (False,False))) != (
                "+accounts" in OPTIONS[tag],"+inbox" in OPTIONS[tag])
                or getattr(engine,"_desk_draw",False)!=("+draw" in OPTIONS[tag])):
            raise ValueError("Unexpected group or accounting treatment")
        if "+inbox" in OPTIONS[tag] and sum(engine._parallel_credits)!=snap.accepted_trade_count:
            raise ValueError("Incomplete credit queue")
        if d[1]!=c.population or d[13]!=snap.accepted_trade_count or d[14]!=snap.proposed_trade_count:
            raise ValueError("Inconsistent counts for counterparty")
        detail = dict(desks=d[0],mean_width=d[1]/d[0],peak_owner_mean=d[4]/d[1],overlap=d[5]/d[1],
                      owners_s=d[3]/1e9,receipts_s=d[15]/1e9,closing_s=d[16]/1e9,
                      locks=d[6],contended=d[7],worker_wait_s=d[8]/1e9,stale_gate=d[9],
                      stale_link=d[10],switched_contact=d[11],changed_balance=d[12],
                      worker_count=d[17],advanced=engine._desk_advanced)
        if "+preflight" in OPTIONS[tag]:
            counts=engine._desk_preflight
            if (not counts[0] or counts[2]>counts[0] or counts[5]>snap.accepted_trade_count
                    or counts[1]-counts[3]+counts[4]>snap.proposed_trade_count):
                raise ValueError("Incomplete preflight")
            result["preflight"]=counts
        result["counter"] = detail
    if tag=="gpusigns" and (engine._parallel_window[1] != c.population or
                             not sum(engine._parallel_bytes)):
        raise ValueError("Not using GPU")
    if check:
        result["state"]=state_id(engine,_metrics_payload(snap,engine))
    return result


def group(source, tags, repeats, workers):
    c = source.config
    if (c.goods,c.acquaintances,c.active_acquaintances,c.demand_candidates,c.supply_candidates)!=(100,)*5:
        raise ValueError("This timing study uses only 100/100")
    records=[]
    warm={}
    for i in range(-1,repeats):
        shift = (max(0,i)//2) % len(tags)
        order = tags[shift:]+tags[:shift]
        if i>=0 and i%2:
            order = order[::-1]
        times = {key:time_one(source,key,workers,i<0) for key in order}
        if i<0:
            warm = times
            for key in ("deskserial8", "deskwalk16", "deskfixed16", "desk1"):
                trials = [v for k,v in times.items() if k==key or k in {key+t for t in ("books","close","fifo")}]
                if len({str(t["state"]) for t in trials})>1:
                    raise ValueError("Accounting alternatives do not agree")
            if len({str(t["state"]) for k,t in times.items() if k in
                    ("gpusigns","live","list1","desk1","owners")})>1:
                raise ValueError("A zero-delay control diverged")
            for name in times:
                other=name.replace("deskdraft","deskwalk").replace("deskdaydraft","deskdaywalk")
                if other in times and times[name]["state"]!=times[other]["state"]:
                    raise ValueError("Speculative scheduling affected live results")
        else:
            records.append(dict(order=order,times=times))
        print(source.cycle+1, i, [(k, round(t["step"],3),
              int(t["accepted_trade_count"])) for k,t in times.items()],flush=True)
    stats=summary(records,tags[0])
    for key in tags:
        measured=[r["times"][key] for r in records]
        for field in ("accepted_trade_count","attempted_per_second","traded_per_second",
                      "living_standard_mean","work_per_s"):
            stats[key][field]=median(t[field] for t in measured)
        if "counter" in measured[0]:
            stats[key]["counter"]={k:median(t["counter"][k] for t in measured)
                                   for k in measured[0]["counter"] if k!="advanced"}
            stats[key]["counter"]["advanced"]=np.median(
                [t["counter"]["advanced"] for t in measured],axis=0).tolist()
    return dict(cycle=source.cycle+1,config=asdict(c),warmup=warm,records=records,summary=stats)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",nargs="+",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",choices=OPTIONS,required=True)
    parser.add_argument("--workers",type=int,default=8,choices=(1,2,4,8))
    parser.add_argument("--repeats",type=int,default=4)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.repeats<1 or args.out.exists() or len(set(args.arms))!=len(args.arms) or len(args.arms)<2:
        parser.error("Use a fresh destination and distinct arms")
    _worker_setup(args.workers)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    data=dict(scope=__doc__, script=digest(Path(__file__)), binary=digest(native_binary_path()),
              workers=args.workers, priority=priority(), controls={k:OPTIONS[k] for k in args.arms},
              anchor=args.arms[0],panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            panel=group(load_checkpoint(path),args.arms,args.repeats,args.workers)
            data["panels"].append(dict(source=digest(path/"checkpoint_latest.npz"),path=str(path),**panel))
            _atomic_write_json(args.out,data)


if __name__=="__main__":
    main()
