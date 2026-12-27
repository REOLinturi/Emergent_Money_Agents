"""Interleaved same-binary treatments. Warm full step, never a kernel timer."""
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
from scripts.benchmark_price_search import check_live, priority, read_control
from scripts.price_search_continuity import MODULES, compare_engines, health
from unittest.mock import patch
from contextlib import ExitStack


def set_variant(name):
    for k in list(os.environ):
        if k.startswith("EM_LAB_"):
            del os.environ[k]
    if name == "control":
        return
    os.environ["EM_LAB_KERNEL"] = "lanes"
    for flag in name.split("+"):
        if flag in ("reference", "column", "lanes"):
            os.environ["EM_LAB_KERNEL"] = flag
        elif flag in ("fifo", "parallel", "packed"):
            os.environ["EM_LAB_LEDGER"] = flag
        elif flag.startswith("desk"):
            suffix=flag[4:]
            if suffix.startswith("serial"):
                os.environ["EM_LAB_DESKSERIAL"]="1"
                suffix=suffix[6:]
            os.environ["EM_LAB_DESK"]=str(int(suffix))
        elif flag in ("visits","own","bothways"):
            os.environ["EM_LAB_RELATIONS"]="both" if flag=="bothways" else flag
        elif flag.startswith("heads"):
            os.environ["EM_LAB_HEADS"] = str(int(flag[5:]))
        elif flag in ("index","back","defer","joint","linear","signs","both","precise","obs","draft","follow","bound","sparse","fused","resident","lazy","direct","reuse","slim","close","soa","joined","news","shopping","evening","ready","accounts","inbox","draw","preflight","daily"):
            os.environ["EM_LAB_"+flag.upper()] = "1"
        elif flag in ("hcpu","hcuda","howner","hserial"):
            os.environ["EM_LAB_HISTORY"]=flag[1:]
        elif flag.startswith("limit"):
            os.environ["EM_LAB_LIMIT"]=str(int(flag[5:]))
        elif flag == "table":
            os.environ["EM_LAB_TABLE"] = "1"
        elif flag == "max":
            os.environ["EM_LAB_MAX"] = "1"
        elif flag == "quotes":
            os.environ["EM_LAB_QUOTES"] = "1"
        elif flag == "slot":
            os.environ["EM_LAB_SLOT"] = "1"
        elif flag == "pipe":
            os.environ["EM_LAB_PIPE"] = "1"
        elif flag.startswith(("cpu","gpu")):
            os.environ["EM_LAB_WIDTH"] = str(int(flag[3:]))
            os.environ["EM_LAB_DEVICE"] = "cuda" if flag.startswith("gpu") else "cpu"
        elif flag.startswith("cap"):
            os.environ["EM_LAB_CAPACITY"] = str(int(flag[3:]))
        else:
            raise ValueError(f"Unknown condition {flag}")


def run_once(source, name, control, workers):
    set_variant(name)
    if os.environ.get("EM_LAB_DESK") or os.environ.get("EM_LAB_NEWS") or os.environ.get("EM_LAB_SHOPPING"):
        raise ValueError("Use phenomena, not an exact timing panel, for economic variants")
    e = clone(source)
    loads = []
    with ExitStack() as context:
        if name == "control":
            def use():
                loads.append(1)
                return control
            for m in MODULES:
                context.enter_context(patch(f"emergent_money.{m}._load_native_search_module",use))
        cpu = process_time()
        start = perf_counter()
        snap = e.step()
        wall = perf_counter()-start
        core = process_time()-cpu
    meta = e._native_basket_execution
    if not check_live(e) or meta["rayon_workers"]!=workers or meta["selected"]!="optimized":
        raise RuntimeError(meta)
    if name == "control":
        if not loads:
            raise RuntimeError("Not using control DLL")
    elif e._parallel_kernel != os.environ["EM_LAB_KERNEL"]:
        raise RuntimeError("Unexpected kernel")
    else:
        if bool(e._parallel_window[0]) != ("EM_LAB_WIDTH" in os.environ):
            raise RuntimeError("Unexpected window")
        if "EM_LAB_LEDGER" in os.environ and sum(e._parallel_credits)!=snap.accepted_trade_count:
            raise RuntimeError("Incomplete receipt experiment")
    return e, snap, dict(step=wall,cpu=core,window=getattr(e,"_parallel_window",None),
                         groups=getattr(e,"_parallel_groups",None),expired=getattr(e,"_parallel_expired",None),transfer=getattr(e,"_parallel_bytes",None),draft=getattr(e,"_parallel_draft",None),receipts=getattr(e,"_parallel_credits",None))


def summary(records,anchor):
    ratios={}
    for name in records[0]["times"]:
        def compare(record):
            t = record["times"]
            return t[anchor]["step"]/t[name]["step"]
        values = [compare(row) for row in records]
        center = median(values)
        mad = median(abs(v-center) for v in values)
        before = [compare(row) for row in records if row["order"].index(anchor)<row["order"].index(name)]
        after = [compare(row) for row in records if row["order"].index(anchor)>row["order"].index(name)]
        wins = sum(r>1 for r in values)
        passes = (len(values)>=4 and center>1+max(.02,mad) and wins>=.75*len(values)
                  and bool(before) and bool(after) and min(median(before),median(after))>1)
        ratios[name] = dict(median_step=median(row["times"][name]["step"] for row in records),
                            median_cpu=median(row["times"][name]["cpu"] for row in records),
                            median_ratio=center,mad=mad,wins=wins,
                            anchor_first=median(before) if before else None,
                            anchor_last=median(after) if after else None,
                            screen_pass=passes)
    return ratios


def screen(path,names,control,workers,repeats):
    source = load_checkpoint(path)
    panel = dict(path=str(path),source=digest(path/"checkpoint_latest.npz"),cycle=source.cycle+1,
                 config=asdict(source.config), repeats=repeats, records=[])
    # Save the first *unmeasured* control for bitwise comparison, not for updates.
    ref = None
    for i in range(-1,repeats):
        shift = max(0,i)//2 % len(names)
        order = names[shift:]+names[:shift]
        if i>=0 and i%2:
            order=order[::-1]
        record = dict(order=order,times={})
        for name in order:
            e,snap,times = run_once(source,name,control,workers)
            if ref is None:
                ref = e
                snapshot = snap
                metrics = _metrics_payload(snap,ref)
                health(ref)
                panel.update(attempts=snap.proposed_trade_count,accepted=snap.accepted_trade_count)
            else:
                if snap!=snapshot or _metrics_payload(snap,e)!=metrics:
                    raise RuntimeError(f"Economy mismatch {path} {i} {name}")
                compare_engines(ref,e,e.cycle)
            record["times"][name] = times
            del e
        if i>=0:
            panel["records"].append(record)
        print(path,i,[(n,round(t["step"],3)) for n,t in record["times"].items()],flush=True)
    panel["summary"] = summary(panel["records"],names[0])
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    parser.add_argument("--arms",nargs="+",required=True)
    parser.add_argument("--control",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--repeats",type=int,default=4)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.repeats<1 or args.workers<1 or len(args.arms)!=len(set(args.arms)):
        parser.error("Use positive counts and distinct treatment names")
    if ("control" in args.arms)!=bool(args.control):
        parser.error("Only the control arm needs a --control binary")
    _worker_setup(args.workers)
    os.environ.update(EM_PRICE_LIVE="1",EM_NATIVE_BASKET_SEARCH="optimized")
    control = read_control(args.control.resolve()) if args.control else None
    report = dict(scope=__doc__, workers=args.workers,priority=priority(),
                  binary=digest(native_binary_path()),control=digest(args.control) if control else None,
                  anchor=args.arms[0],states="71 arrays, state scalars, cfg, history, counters, metrics",panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            report["panels"].append(screen(path,args.arms,control,args.workers,args.repeats))
            _atomic_write_json(args.out,report)


if __name__=="__main__":
    main()
