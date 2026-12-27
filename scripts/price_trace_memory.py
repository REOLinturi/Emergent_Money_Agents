"""Audit Python observer memory without changing any prices or execution flags."""
import argparse
from collections import Counter
import ctypes
import gc
import json
import os
from pathlib import Path
import types
import weakref
from time import perf_counter

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.mature_capture import as_trades
from scripts.observe_price_chains import history
from scripts.run_price_assortment import observations
from scripts.run_price_network import measure


def memory():
    """Private committed bytes, working set and peak on Windows; do not install dependencies."""
    if os.name!="nt":
        return {}
    from ctypes import wintypes

    class Counts(ctypes.Structure):
        _fields_ = [("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[
            (n,ctypes.c_size_t) for n in ("peak","resident","qp","q","np","n","file","fpeak","private")]
    counts = Counts()
    counts.cb = ctypes.sizeof(counts)
    handle = ctypes.WinDLL("kernel32",use_last_error=True).GetCurrentProcess
    handle.restype = wintypes.HANDLE
    call = ctypes.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
    call.restype = wintypes.BOOL
    call.argtypes = [wintypes.HANDLE,ctypes.POINTER(Counts),wintypes.DWORD]
    if not call(handle(),ctypes.byref(counts),counts.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {f+"_mib":round(getattr(counts,f)/(1<<20),2) for f in ("peak","resident","private")}


def frames():
    result = Counter()
    for obj in gc.get_objects():
        if isinstance(obj, types.FrameType):
            code = obj.f_code
            result[Path(code.co_filename).name+":"+code.co_name] += 1
    return dict(result.most_common(24))


def audit_one(e, reference):
    before = e.state.purchase_price.copy(), e.state.sales_price.copy()
    speed = e.state.efficiency.copy()
    _, _, row = measure(e,None)
    trades = as_trades(e)
    r = observations(e.config,e.state,before,speed,trades)
    metrics, decisions = reference[e.cycle]
    if (row["metrics"]!=metrics or any(decisions[k]!=v for k,v in row["decisions"].items())
            or r["prices"]["trades"]!=metrics["accepted_trade_count"]):
        raise ValueError(f"Different history at {e.cycle}")
    return dict(decisions=row["decisions"],accepted=r["prices"]["trades"]),{
        k:weakref.ref(obj) for k,obj in (("buy",before[0]),("sell",before[1]),("speed",speed),
              ("raw",e._inventory_trades),("trades",trades),("observed",e._inventory_no_pay))}


def audit_case(folder, start, count, interval):
    e = load_checkpoint(folder/f"state_{start}")
    if e.cycle != start:
        raise ValueError("Wrong restart")
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    original = history(folder,start+1,start+count)
    checkpoints = []
    gc.collect()
    initial = memory()
    prior = {}
    for i in range(1,count+1):
        t = perf_counter()
        control, refs = audit_one(e,original)
        before = memory()
        seen = sorted(k for k,w in prior.items() if w() is not None)
        describe = frames() if i==count else {}
        released = gc.collect() if i==count or interval and i%interval==0 else None
        after = memory()
        alive = sorted(k for k,w in prior.items() if w() is not None)
        record = dict(cycle=e.cycle, control=control, before=before, after=after,
                      previous=seen, remaining=alive, objects=released, frames=describe,
                      seconds=perf_counter()-t)
        checkpoints.append(record)
        prior = refs
        print(e.cycle,interval,control["accepted"],before,after,alive,flush=True)
    return dict(initial=initial,every=interval,samples=checkpoints)


def run(folder, start, steps):
    if not 2 <= steps <= 16:
        raise ValueError("Only a short memory probe")
    record = dict(runs=[],source=folder.as_posix(),start=start,steps=steps,
                  priority=priority(),native=digest(native_binary_path()),
                  ledger=digest(folder/"complete.json"),
                  checkpoint=digest(folder/f"state_{start}"/"checkpoint_latest.npz"),
                  method=digest(Path(__file__)))
    for interval in (0,2):
        test = audit_case(folder,start,steps,interval)
        if record["runs"] and ([c["control"] for c in test["samples"]] !=
                [c["control"] for c in record["runs"][0]["samples"]]):
            raise ValueError("Different offers")
        record["runs"].append(test)
        gc.collect()
    return record


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--start",type=int,default=300)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--out",type=Path,required=True)
    options = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(options.out,run(options.folder,options.start,options.steps))
