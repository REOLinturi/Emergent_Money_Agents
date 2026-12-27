"""Alternate two real economies, not the answers to one another's decisions.

Compare the small ordered W32 DLL with one experimental desk configuration.
Timed steps include the normal metrics line and, by default, an uncompressed
checkpoint every five turns. Verification, warm-up, restart, and supplementary
material audits are isolated from performance. Only one step runs at a time.
"""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority, read_control
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab.phenomena import ARMS, observe, sample
from scripts.parallel_lab.screen import set_variant
from scripts.parallel_lab.workers import state_id
from scripts.price_search_continuity import MODULES, compare_engines, health


def timing(panels, names):
    """Match dates; an untimed date cannot contribute to either side."""
    left, right = [panels[key]["rows"] for key in names]
    if not left or len(left)!=len(right) or len(names)!=2:
        raise ValueError("Missing or repeated clock sample")
    pairs=[]
    for a,b in zip(left,right):
        if (a["cycle"]!=b["cycle"] or a["first"]!=b["first"] or a["first"] not in names
                or a["saved"]!=b["saved"] or (a["step"] is None)!=(b["step"] is None)):
            raise ValueError("Different sample dates")
        if a["step"] is not None:
            pairs.append((a,b))
    results={}
    for i,name in enumerate(names):
        rows=[p[i] for p in pairs]
        if not rows:
            continue
        wall=sum(row["wall"] for row in rows)
        cost=sum(row["accepted_trade_count"] for row in rows)
        if not all(row["step"]>0. and row["report"]>=0. and row["save"]>=0.
                   and abs(row["step"]+row["report"]+row["save"]-row["wall"])<1.e-7
                   and np.isfinite(row["wall"]) for row in rows):
            raise ValueError("Clock mismatch")
        results[name]=dict(observations=len(rows),saves=sum(row["saved"] for row in rows),
                           wall=wall, avg=wall/len(rows), middle=median(r["wall"] for r in rows),
                           us_per_trade=1.e6*wall/cost if cost else None,trades=int(cost),
                           **{k:sum(r[k] for r in rows)/len(rows) for k in ("step","report","save")})
    if not pairs:
        return None
    a,b=names
    def subset(first):
        data=[row for row in pairs if first is None or row[0]["first"]==first]
        if not data:
            return None
        ratios=[x["wall"]/y["wall"] for x,y in data]
        return dict(n=len(data),ratio=sum(x["wall"] for x,y in data)/sum(y["wall"] for x,y in data),
                    median=median(ratios),wins=sum(v>1 for v in ratios))
    return dict(means=results,pooled=subset(None),when_first={k:subset(k) for k in names},
                step_ratio=results[a]["step"]/results[b]["step"])


def validate(e, name, args, snap):
    c=e.config
    meta=e._native_basket_execution
    if (not check_live(e) or meta["rayon_workers"]!=args.workers or meta["selected"]!="optimized"):
        raise ValueError(f"Fallback, wrong pool or policy: {meta}")
    if name=="ordered":
        if e._parallel_kernel!="ordered" or e._parallel_window[1]!=c.population:
            raise ValueError("Not the separate ordered search")
        return
    if getattr(e,"_desk_daily",False)!=("+daily" in ARMS[name]):
        raise ValueError("Unexpected calendar")
    if "+preflight" in ARMS[name] and not e._desk_preflight[0] and c.population>200:
        raise ValueError("No provisional decisions")
    if e._parallel_kernel!="lanes":
        raise ValueError("Wrong laboratory search")
    d=e._parallel_counter
    flags=ARMS[name]
    if (d[1]!=c.population or d[13]!=snap.accepted_trade_count or d[14]!=snap.proposed_trade_count
            or e._desk_draw!=("+draw" in flags) or tuple(e._desk_options)!=(
                "+accounts" in flags, "+inbox" in flags) or
            ("+inbox" in flags and sum(e._parallel_credits)!=snap.accepted_trade_count)):
        raise ValueError("Unexecuted desk option, duplicate or missed agent")


def advance(e, name, args, control, folder, stream, audit, save, first):
    set_variant("control" if name=="ordered" else ARMS[name])
    t=e.cycle+1
    proof=None
    with ExitStack() as context:
        used=[]
        if name=="ordered":
            def load():
                used.append(True)
                return control
            for mod in MODULES:
                context.enter_context(patch(f"emergent_money.{mod}._load_native_search_module",load))
        start=perf_counter()
        if audit:
            snap,proof=sample(e,args.workers)
        else:
            snap=e.step()
        edge=perf_counter()
        record=_metrics_payload(snap,e)
        if stream is not None:
            stream.write(json.dumps(record,allow_nan=False)+"\n")
            stream.flush()
        visible=perf_counter()
        if save:
            save_checkpoint(e,folder,compressed=False)
        finish=perf_counter()
        if name=="ordered" and not used:
            raise ValueError("Control DLL was not selected")
    if t!=e.cycle:
        raise ValueError("Calendar skipped")
    validate(e,name,args,snap)
    health(e)
    times=dict(step=edge-start,report=visible-edge,save=finish-visible,wall=finish-start)
    if audit:
        times={k:None for k in times}
    row=dict(**observe(e,snap,record),**times,saved=save,first=first,proposed=int(snap.proposed_trade_count))
    return row,proof,record


def trial(key,control,args,folder,index):
    source=digest(key/"checkpoint_latest.npz") if args.checkpoints else str(key)
    names=("ordered",args.arm)
    def fresh():
        if args.checkpoints:
            return load_checkpoint(key)
        return SimulationEngine.create(scaled_config(key,"retail",args.population,100,100))
    for name in names:
        e=fresh()
        c=e.config
        if not (c.goods==c.active_acquaintances==c.acquaintances==c.demand_candidates==c.supply_candidates==100
                and c.experimental_personal_prices
                and (c.experimental_consumption_rule=="proportional" or
                     (c.experimental_consumption_rule=="baseline" and not args.audit))
                and c.experimental_session_replan_after_trade and c.experimental_stock_f64):
            raise ValueError("Not a full 100/100 personal basket")
        advance(e,name,args,control,None,None,False,False,name)
        del e
    models={k:fresh() for k in names}
    start=models[names[0]].cycle
    compare_engines(*models.values(), start, saved=True)
    records={k:dict(arm=k,source=source,start=start,config=asdict(c),rows=[],audits=[],reloaded=[],
                    settings=ARMS.get(k,"ordered"),path=str(key) if args.checkpoints else None) for k in names}
    totals=np.zeros(18,dtype=np.uint64)
    slots=None
    advanced=np.zeros(2,dtype=np.uint64)
    with ExitStack() as stack:
        streams={k:stack.enter_context((folder/f"{k}.jsonl").open("x",encoding="utf-8")) for k in names}
        for j in range(1,args.steps+1):
            order=names if (j-1+index)%2==0 else names[::-1]
            audit=args.audit!=0 and (j in (1,args.steps) or j%args.audit==0)
            save=j%args.save==0 or j==args.steps
            reload=save and j in (args.restart,args.steps)
            for name in order:
                e=models[name]
                path=folder/name
                row,proof,report=advance(e,name,args,control,path,streams[name],audit,save,order[0])
                records[name]["rows"].append(row)
                if proof is not None:
                    records[name]["audits"].append(proof)
                    if e._dated_proof is not None:
                        records[name].setdefault("postings",[]).append(e._dated_proof)
                if name==args.arm:
                    totals+=np.asarray(e._parallel_counter,dtype=np.uint64)
                    advanced+=np.asarray(e._desk_advanced,dtype=np.uint64)
                    z=np.asarray(e._parallel_queue,dtype=np.uint64).reshape(-1,5)
                    slots=z if slots is None else slots+z
                if j==args.steps:
                    records[name]["final"]=state_id(e,report)
                if reload:
                    restored=load_checkpoint(path)
                    compare_engines(e,restored,e.cycle,saved=True)
                    records[name]["reloaded"].append(e.cycle)
                    models[name]=restored
                    del e,restored
            if j%10==0 or j==args.steps:
                print(source[:8],j,[(k,round(v["rows"][-1]["living_standard_mean"],2),
                      round(v["rows"][-1]["wall"] or 0.,3)) for k,v in records.items()],flush=True)
    for k in names:
        path=folder/f"{k}.jsonl"
        with path.open(encoding="utf-8") as stream:
            dates=[json.loads(line)["cycle"] for line in stream]
        if dates!=list(range(start+1,start+args.steps+1)):
            raise ValueError("Incomplete report stream")
        records[k]["metrics_digest"]=digest(path)
    if args.arm=="desk1" and (records["ordered"]["final"]!=records[args.arm]["final"] or
            records["ordered"]["metrics_digest"]!=records[args.arm]["metrics_digest"]):
        raise ValueError("A single desk must preserve ordered economics")
    records[args.arm].update(desk=totals.tolist(),queue=slots.tolist(),advanced=advanced.tolist())
    return list(records.values()),dict(source=source,timing=timing(records,names))



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--ordered",required=True,type=Path)
    parser.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    parser.add_argument("--seeds",nargs="*",type=int,default=[])
    parser.add_argument("--population",type=int,default=10000)
    parser.add_argument("--arm",choices=[k for k in ARMS if k.startswith("desk")],required=True)
    parser.add_argument("--workers",type=int,choices=(1,2,4,8),default=8)
    parser.add_argument("--steps",type=int,required=True)
    parser.add_argument("--save",type=int,default=5)
    parser.add_argument("--audit",type=int,default=0)
    parser.add_argument("--burn",type=int,default=0)
    parser.add_argument("--restart",type=int,default=0)
    args=parser.parse_args()
    if (args.out.exists() or bool(args.seeds)==bool(args.checkpoints) or not 101<=args.population<=10000
            or args.steps<1 or args.save<=0 or not 0<=args.burn<args.steps or not 0<=args.restart<args.steps
            or args.restart%args.save!=0 or args.audit<0 or len(set(args.seeds))!=len(args.seeds)
            or len(set(args.checkpoints))!=len(args.checkpoints)):
        parser.error("Use a new output file, distinct sources and a scheduled restart")
    _worker_setup(args.workers)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    control=read_control(args.ordered.resolve())
    data=dict(scope=__doc__,script=digest(Path(__file__)),ordered=digest(args.ordered),
              binary=digest(native_binary_path()),workers=args.workers,save=args.save,
              priority=priority(),burn=args.burn,audit_interval=args.audit,steps=args.steps,
              controls=["ordered",args.arm],panels=[],results=[])
    if data["binary"]==data["ordered"]:
        raise ValueError("This benchmark requires the separate W32 control")
    with AwakeGuard():
        for i,key in enumerate(args.checkpoints or args.seeds):
            with tempfile.TemporaryDirectory(dir="tmp") as work:
                panels,scores=trial(key,control,args,Path(work),i)
            data["panels"].extend(panels)
            data["results"].append(scores)
            _atomic_write_json(args.out,data)
            print(scores,flush=True)


if __name__=="__main__":
    main()
