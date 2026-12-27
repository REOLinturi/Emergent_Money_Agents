"""Rotate the starting point of a complete serial cycle, only in the isolated audit build."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import (_worker_setup, native_binary_path, array_fields,
                                              health_checks, COUNTERS)
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import assert_decisions, FIELDS
from scripts.benchmark_price_search import priority
from scripts.benchmark_basket_production import clone
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config
from scripts.price_network_accounts import account
from scripts.run_price_network import PAIRS, POLICIES, END, cases, committed, put_arrays
from scripts.run_price_trials import decision_hashes

SCENARIOS = dict(control=(0, 0), shifted=(0, 500), beginning=(0, 40),
                 later=(40, 500), mature=(400, 500), pulse=(400, 401))
PANELS = ("living", "fixed", "target", "income", "equal_units", "skill", "volume",
          "production", "retail", "assets", "active", "passive", "pre", "post", "failure")
SOURCES = ("price_clock_start.patch","price_clock.py","price_network_accounts.py",
           "run_price_network.py","run_price_trials.py")


def offset(scenario, n, t):
    if n < 2 or n % 2 or not (1 <= t <= END):
        raise ValueError("Expected complete halves and a valid time")
    a,b = SCENARIOS[scenario]
    return n//2 if a < t <= b else 0


def order(ids, n, start):
    if (ids.ndim!=1 or not 0<=start<n or not np.isfinite(ids).all()
            or np.any(ids<0) or np.any(ids>=n) or not np.equal(ids,ids.astype(int)).all()):
        raise ValueError("Missing or invalid actor")
    ranks = (ids.astype(np.int64)-start)%n
    if np.any(np.diff(ranks)<0):
        raise ValueError("Turns not in the specified order")
    return ranks


def at_turn(trades, n, start):
    a,b = trades["actor"],trades["peer"]
    ra=order(a,n,start)
    if np.any((b<0)|(b>=n)|(a==b)):
        raise ValueError("Not a partner")
    rb=(b.astype(np.int64)-start)%n
    # The accounting checker, not the simulation, expects initiator-ID order.
    turn=np.searchsorted(ra,n-start)
    sorted_rows=np.concatenate((trades[turn:],trades[:turn])) if 0<turn<len(ra) else trades
    who=dict(active=np.bincount(a,minlength=n),passive=np.bincount(b,minlength=n),
             pre=np.bincount(b[ra<rb],minlength=n),post=np.bincount(b[ra>rb],minlength=n))
    np.testing.assert_array_equal(who["passive"],who["pre"]+who["post"])
    return sorted_rows,who


def step(e, start, mode="optimized"):
    n=e.config.population
    e._price_clock_start=start
    e._inventory_choice_stride=1_000_000
    e._trace_price_attempts=True
    old=e.state.stock.copy()
    os.environ["EM_NATIVE_BASKET_SEARCH"]=mode
    snap=e.step()
    details=e._native_basket_execution
    if (details["selected"]!=mode or details["rayon_workers"]!=8
            or details["live"]!=(mode=="optimized")
            or getattr(e,"_price_clock_cycle",None)!=(e.cycle,start,n*5)):
        raise ValueError(f"Incorrect driver: {details}")
    trades=as_trades(e)
    attempts=e._price_attempts.reshape(-1,len(FIELDS))
    order(attempts[:,0],n,start)
    ledger,counts=at_turn(trades,n,start)
    if snap.accepted_trade_count!=len(trades) or snap.proposed_trade_count!=len(attempts):
        raise ValueError("Missing offers or incomplete settlements")
    panel,checks=account(e.config,e.state,old,ledger)
    np.testing.assert_array_equal(panel["volume"],counts["active"]+counts["passive"])
    panel.update(counts,failure=e.state.period_failure.copy())
    payload=_metrics_payload(snap,e)
    np.testing.assert_allclose(checks["output"],payload["production_time_value"],rtol=2e-6)
    np.testing.assert_allclose(panel["living"].mean(),payload["living_standard_mean"],rtol=3e-6)
    report=dict(cycle=e.cycle,first=start,decisions=decision_hashes(e,trades),
                metrics=payload,checks=checks)
    del e._price_attempts
    return panel,report,attempts,trades


def same_state(a,b):
    if a.config!=b.config or a.cycle!=b.cycle or a.history!=b.history:
        raise ValueError("Age, configuration or reports differ")
    x,y=dict(array_fields(a.state)),dict(array_fields(b.state))
    if x.keys()!=y.keys():
        raise ValueError("Different simulation arrays")
    for k,data in x.items():
        np.testing.assert_array_equal(data,y[k],strict=True,err_msg=k)
    return len(x)


def compare(src, shifts):
    a,b=clone(src),clone(src)
    records=[]
    n=a.config.population
    for shift in shifts:
        start=n//2 if shift else 0
        left=step(a,start,"reference")
        right=step(b,start)
        assert_decisions(left[2],right[2])
        np.testing.assert_array_equal(left[3],right[3],strict=True)
        if left[1]!=right[1] or any(getattr(a,k)!=getattr(b,k) for k in COUNTERS):
            raise ValueError("Mismatched metrics or counters")
        ok=health_checks(b)
        if ok["nonfinite_fields"] or ok["minimum_stock"]<0. or ok["retailer_negative_margin_count"]:
            raise ValueError("Invalid stock, price or state")
        records.append(dict(cycle=b.cycle, start=start, arrays=same_state(a,b),
                            attempts=len(left[2]), transactions=len(left[3]),
                            decisions=left[1]["decisions"]))
    return records


def verify_cases(checkpoints):
    report=dict(native=digest(native_binary_path()),priority=priority(),
                method=method(),cases={})
    for arm in POLICIES:
        e=SimulationEngine.create(scaled_config(2129,arm,80,12,16))
        report["cases"][arm]=compare(e,[0,1,1,0]*4)
    for folder in checkpoints:
        report["cases"][folder.as_posix()]=compare(load_checkpoint(folder),[0,1,0])
    return report


def method():
    return {f:digest(Path(__file__).with_name(f)) for f in SOURCES}


def base_trial(folder,case):
    proof=json.loads((folder/"trial.json").read_bytes())
    if (proof["case"]!=asdict(case) or proof["reverse"] or proof["end"]!=END or
            case.talent!=case.early or case.early!=case.late or
            proof["accounts"]!=digest(Path(__file__).with_name("price_network_accounts.py")) or
            proof["script"]!=digest(Path(__file__).with_name("run_price_network.py"))):
        raise ValueError("Unmatched control")
    meta=committed(folder,proof)
    if meta["cycles"]!=END:
        raise ValueError("Incomplete control")
    refs={}
    for t in sorted(map(int,meta["blocks"])):
        for row in json.loads((folder/f"rows_{t}.json").read_bytes()):
            if row["cycle"]!=len(refs)+1:
                raise ValueError("Out-of-order reference journal")
            refs[row["cycle"]]=row
    if len(refs)!=END:
        raise ValueError("Missing reference")
    return refs,folder/meta["resume"]


def period(eng, folder, scenario, last, refs, original):
    first=eng.cycle+1
    n=eng.config.population
    trail=hashlib.sha256()
    data={k:[] for k in PANELS}
    changes=[]
    turnover=0
    worst=0.
    for t in range(first,last+1):
        start=offset(scenario,n,t)
        panels,row,_,_=step(eng,start)
        if eng.cycle!=t:
            raise ValueError("Unexpected cycle")
        if original and any(row[k]!=refs[t][k] for k in ("decisions","checks","metrics","cycle")):
            raise ValueError(f"Unmodified history changed at {eng.cycle}")
        if row["decisions"]!=refs[t]["decisions"]:
            changes.append(t)
        turnover+=row["metrics"]["accepted_trade_count"]
        worst=max(worst,row["checks"]["max_error_fraction"])
        trail.update(json.dumps(row,sort_keys=True,allow_nan=False).encode())
        for k in data:
            data[k].append(panels[k])
    path=folder/f"{scenario}_{first}_{last}.npz"
    put_arrays(path,{k:np.stack(seq) for k,seq in data.items()})
    return dict(first=first,last=last,file=path.name,sha=digest(path),
                trace=trail.hexdigest(),trades=turnover,worst=worst,
                changed=len(changes),first_changed=changes[0] if changes else None)


def run(case, root, source, audit):
    folder=root/case.name
    folder.mkdir(parents=True,exist_ok=True)
    ref=source/case.name
    meta=dict(case=asdict(case),native=digest(native_binary_path()),method=method(),
              reference=digest(ref/"complete.json"),audit=digest(audit))
    cfg=case.config(1)
    if (cfg.population,cfg.goods,cfg.acquaintances,cfg.active_acquaintances)!=(3000,30,100,100):
        raise ValueError("Unexpected configuration")
    manifest=folder/"manifest.json"
    if manifest.exists():
        if meta!=json.loads(manifest.read_bytes()):
            raise ValueError("Changed inputs or binary")
    else:
        _atomic_write_json(manifest,meta)
    refs,control=base_trial(ref,case)
    complete=folder/"complete.json"
    if complete.exists():
        saved=json.loads(complete.read_bytes())
        if saved["inputs"]!=meta:
            raise ValueError("Wrong result set")
        for group in saved["parts"].values():
            for record in group:
                if digest(folder/record["file"])!=record["sha"]:
                    raise ValueError("Modified panel")
        return
    results={}
    # Both middle-start runs branch from the same unaltered history.
    for initial,other,has_late in (("control","later",True),("shifted","beginning",False)):
        e=case.fresh()
        if e.config!=cfg:
            raise ValueError("Inconsistent draw seeds")
        base=period(e,folder,initial,40,refs,has_late)
        results[initial]=[base]
        fork=clone(e)
        if has_late:
            body=period(e,folder,initial,400,refs,True)
            results[initial].append(body)
            closing=clone(e)
            results[initial].append(period(e,folder,initial,END,refs,True))
            same_state(e,load_checkpoint(control))
        else:
            results[initial].append(period(e,folder,initial,END,refs,False))
        print(case.name,initial,"verified",flush=True)
        results[other]=[base,period(fork,folder,other,END,refs,False)]
        print(case.name,other,"complete",flush=True)
        if has_late:
            impulse=period(closing,folder,"mature",401,refs,False)
            for variant in ("mature","pulse"):
                results[variant]=[base,body,impulse,period(clone(closing),folder,variant,END,refs,False)]
                print(case.name,variant,"complete",flush=True)
    _atomic_write_json(complete,dict(inputs=meta,parts=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    p.add_argument("--out",type=Path)
    p.add_argument("--root",type=Path,default=Path("runs/price_network"))
    args=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        if args.checkpoints:
            if args.out:
                p.error("First verify the audit, then run the crossed trial")
            report=verify_cases(args.checkpoints)
            if args.audit.exists() and json.loads(args.audit.read_bytes())!=report:
                raise ValueError("Refusing to overwrite an inconsistent audit")
            _atomic_write_json(args.audit,report)
            print("Audit passed",flush=True)
        elif args.out:
            evidence=json.loads(args.audit.read_bytes())
            if (evidence["native"]!=digest(native_binary_path()) or evidence["method"]!=method()
                or len(evidence["cases"])<4):
                raise ValueError("No matching audit")
            for case in cases(PAIRS)[::4]:
                run(case,args.out,args.root,args.audit)
        else:
            p.error("Provide --checkpoints for the audit or --out for the experiment")
