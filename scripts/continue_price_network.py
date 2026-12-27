"""Audit an unmodified continuation, or start a fresh scale control with the same measurements."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config, verify_checkpoint
from scripts.run_price_network import POLICIES, measure, write_block, verify
from scripts.run_price_trials import diagnostics

INTERVAL = 25
STARTS = (40,150,300,450,500,550,950,1450,1950,2450,2950)


def schedule(start,end):
    if start not in (0,500) or end<=start or end%INTERVAL:
        raise ValueError("Use a new control or a validated 500-cycle trajectory")
    return sorted({n for n in [40,*range(INTERVAL,end+1,INTERVAL)] if start<n<=end})


def preserve(n):
    return n in STARTS or n%500==0


def product_observations(cfg,s,efficiency,t):
    made = s.produced_this_period.astype(float)
    qty = made.sum(axis=0)
    top = made.argmax(axis=0)
    g = np.arange(cfg.goods)
    demand = s.base_need+(s.needs_level[:,None]-np.float32(1)).clip(min=0)*s.market.previous_elastic_need
    low = s.needs_level<np.float32(cfg.small_needs_increase)
    demand[low] = s.base_need[low]
    used = demand.astype(float)-s.need
    idx = ~t["inventory"]
    def fraction(num,den):
        return np.divide(num,den,out=np.zeros_like(qty),where=den>0)
    def total(gi,amount=None):
        return np.bincount(gi,weights=amount,minlength=cfg.goods)
    def weighted(k,field):
        return total(t[k],t[k+"_gross"]-t[k+"_net"] if field=="loss" else t[k+"_"+field])
    available = made[top,g]
    lens = dict(output=qty,active=(made>0).sum(axis=0),
                effective=fraction(qty**2,(made*made).sum(axis=0)),top=top,
                share=fraction(available,qty),speed=efficiency[top,g],
                focus=available/np.maximum(efficiency[top,g].astype(float),1e-6)/cfg.cycle_time_budget,
                need=demand.sum(axis=0,dtype=float),consumption=used.sum(axis=0),
                inventory=s.stock.sum(axis=0),spoilage=s.spoilage.sum(axis=0,dtype=float),
                losses=weighted("x","loss")+weighted("y","loss"),
                gross=weighted("x","gross")+weighted("y","gross"),
                pay=total(t["y"][idx]),pay_units=total(t["y"][idx],t["y_gross"][idx]),
                direct=total(t["x"][idx],t["x_net"][idx]),
                merchants=(s.role==11).sum(axis=0))
    if (max(lens["focus"])>1.0001 or (used<0).any() or
            not all(np.isfinite(v).all() for v in lens.values())):
        raise ValueError("Implausible production time or consumption")
    return {k:x.tolist() for k,x in lens.items()}


def commit_state(e,folder,done):
    slot = (f"state_{e.cycle}" if preserve(e.cycle) else
            ("resume_b" if done.get("resume")=="resume_a" else "resume_a"))
    dest = folder/slot
    save_checkpoint(e,dest,compressed=False)
    count = verify_checkpoint(e,dest)
    hashes = {ext:digest(dest/f"checkpoint_latest.{ext}") for ext in ("json","npz")}
    done.update(cycles=e.cycle,resume=slot,fields=count,**hashes)
    if preserve(e.cycle):
        done["archives"][slot] = hashes
    _atomic_write_json(folder/"complete.json",done)


def verified_states(folder,manifest,deep=False):
    row = json.loads((folder/"complete.json").read_bytes())
    if row["manifest"]!=manifest:
        raise ValueError("Different experiment")
    start = manifest["start"]
    cuts = schedule(start,manifest["end"])
    if row["cycles"] not in [start,*cuts]:
        raise ValueError("Unexpected checkpoint")
    expected = [n for n in cuts if n<=row["cycles"]]
    if set(row["blocks"])!={str(n) for n in expected}:
        raise ValueError("Incomplete trajectory")
    for n in expected:
        block = row["blocks"][str(n)]
        if set(block)!={f"block_{n}.npz",f"rows_{n}.json"}:
            raise ValueError("Missing or unexpected block files")
        for file in block:
            if digest(folder/file)!=block[file]:
                raise ValueError("Changed evidence: "+file)
    slots = {f"state_{i}" for i in ([start] if start else [])+expected if preserve(i)}
    if set(row["archives"])!=slots:
        raise ValueError("Missing state archive")
    to_check = {row["resume"]:row}
    if deep:
        to_check.update(row["archives"])
    for slot,info in to_check.items():
        for ext in ("json","npz"):
            if digest(folder/slot/f"checkpoint_latest.{ext}")!=info[ext]:
                raise ValueError("Changed checkpoint")
    return row


def trial(root,source,seed,arm,end,population):
    folder = root/f"{seed}_{arm}"
    cfg = scaled_config(seed,arm,population,30,100)
    start = 500 if source else 0
    limits = schedule(start,end)
    if source and population!=3000:
        raise ValueError("Do not resize a checkpoint")
    prior = source/folder.name if source else None
    signature = dict(seed=seed,arm=arm,start=start,end=end,config=asdict(cfg),
                     source=prior.as_posix() if prior else None,
                     original=digest(prior/"verified.json") if prior else None,
                     native=digest(native_binary_path()),
                     scripts={f:digest(Path(__file__).with_name(f)) for f in (
                         "continue_price_network.py","run_price_network.py",
                         "price_network_accounts.py","run_price_trials.py")})
    file = folder/"trial.json"
    if file.exists():
        if json.loads(file.read_bytes())!=signature:
            raise ValueError("Refusing to mix experiments")
    else:
        folder.mkdir(parents=True,exist_ok=False)
        _atomic_write_json(file,signature)
    if (folder/"complete.json").exists():
        done = verified_states(folder,signature)
        if done["cycles"]==end:
            return
        e = load_checkpoint(folder/done["resume"])
    else:
        if prior:
            reference = verify(source,prior.name,start)
            if not reference or len(reference)!=start:
                raise ValueError("Missing validated prefix")
            e = load_checkpoint(prior)
            if e.cycle!=start or e.config!=cfg:
                raise ValueError("Earlier trajectory is incompatible")
            if reference[start][0]["cycle"]!=e.cycle:
                raise ValueError("Missing last metric")
        else:
            e = SimulationEngine.create(cfg)
        done = dict(manifest=signature,blocks={},archives={})
        if prior:
            commit_state(e,folder,done)
        else:
            done["cycles"] = 0
    if e.config!=cfg or e.cycle!=done["cycles"]:
        raise ValueError("Resume mismatch")
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    for limit in limits:
        if limit<=e.cycle:
            continue
        data, log, edges = [], [], []
        t0 = perf_counter()
        while e.cycle<limit:
            before = e.state.purchase_price.copy(),e.state.sales_price.copy()
            efficiency = e.state.efficiency.copy()
            values,edge,row = measure(e,None)
            t = as_trades(e)
            exceptions = []
            row.update(prices=diagnostics(before,t,e.state,exceptions),
                       products=product_observations(cfg,e.state,efficiency,t),exceptions=exceptions)
            if row["prices"]["loss"]:
                raise ValueError(f"Material private loss {e.cycle}: {exceptions[:2]}")
            data.append(values)
            log.append(row)
            if edge is not None:
                edges.append(edge)
        done["blocks"][str(limit)] = write_block(folder,limit,data,log,edges,e.state)
        commit_state(e,folder,done)
        print(folder.name,limit,round(values["living"].mean(),3),
              round(float(np.median(values["living"])),3),round((perf_counter()-t0)/len(data),3),
              flush=True)
    verified_states(folder,signature,deep=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--source",type=Path,help="Directory of validated 500-cycle first legs; omit for fresh trial")
    p.add_argument("--seed",type=int,default=2129)
    p.add_argument("--arms",nargs="+",choices=POLICIES,default=POLICIES)
    p.add_argument("--end",type=int,default=3000)
    p.add_argument("--population",type=int,default=3000)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        for arm in args.arms:
            trial(args.root,args.source,args.seed,arm,args.end,args.population)
