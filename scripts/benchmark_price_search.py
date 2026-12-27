"""Matched optimized full steps, alternate identical states and verify every repeat."""
import argparse
import ctypes
from dataclasses import asdict, replace
import importlib.util
import json
import os
from pathlib import Path
from statistics import median

import numpy as np

from emergent_money.agent_wave_probe import (COUNTERS, compare_states, health_checks,
                                              native_binary_path, _worker_setup, array_fields)
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import load_checkpoint, _metrics_payload, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_basket_production import timed_cycle


def read_control(path):
    spec = importlib.util.spec_from_file_location('price_control._legacy_native_search',path)
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    return control


def priority():
    if os.name!="nt":
        return None
    kernel = ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetPriorityClass.argtypes = [ctypes.c_void_p]
    kernel.GetPriorityClass.restype = ctypes.c_uint
    actual = kernel.GetPriorityClass(kernel.GetCurrentProcess())
    if actual!=64:
        raise RuntimeError(f"Expected Idle, got {actual}")
    return actual


def check_live(engine):
    live = getattr(engine, "_price_live", False)
    if "EM_PRICE_LIVE" in os.environ and live != (os.environ["EM_PRICE_LIVE"] == "1"):
        raise ValueError(f"Unexpected live search selection: {live}")
    return live


def check(pair, workers):
    a, left, _ = pair["control"]
    b, right, _ = pair["candidate"]
    for engine in (a,b):
        mode = engine._native_basket_execution
        if mode["selected"]!="optimized" or mode["rayon_workers"]!=workers:
            raise ValueError(f"Unmatched mode {mode}")
    if left!=right or _metrics_payload(left,a)!=_metrics_payload(right,b):
        raise AssertionError("Different snapshot or welfare measures")
    if any(getattr(a,k)!=getattr(b,k) for k in COUNTERS):
        raise AssertionError("Different counters")
    diff = compare_states(a,b)
    if diff["mismatches"]:
        raise AssertionError(diff)
    health = health_checks(b)
    if health["nonfinite_fields"] or health["minimum_stock"]<0 or health["retailer_negative_margin_count"]:
        raise AssertionError(health)
    stats = getattr(b, "_price_pipeline_stats", None)
    result = dict(arrays=len(list(array_fields(b.state))), fields=len(_metrics_payload(right,b)),
                  counters=len(COUNTERS), trades=right.accepted_trade_count, equal=True,
                  live=check_live(b), control_live=getattr(a, "_price_live", False))
    if stats is not None:
        result["prep_overlap"] = dict(enabled=stats[0], invalidated=stats[1])
    if hasattr(b,"_price_restarts"):
        result["sessions_reopened"] = b._price_restarts
    return result


def source_state(path, cold_prices):
    source = load_checkpoint(path)
    if not cold_prices:
        return source
    # Performance fixture only. Never publish this counterfactual as a continuation.
    if source.config.experimental_personal_prices:
        raise ValueError("A real personal price history already exists")
    config = replace(source.config,experimental_stock_f64=True,tce_f64=True,
                     experimental_inventory_bid_limit=True,experimental_personal_prices=True,
                     experimental_retail_price_window=4)
    state = source.state
    state.stock = state.stock.astype(np.float64)
    state.market.periodic_tce_cost = state.market.periodic_tce_cost.astype(np.float64)
    state.market.cost_of_tce_in_time = state.market.cost_of_tce_in_time.astype(np.float64)
    state.price_observations = np.zeros((*config.agent_good_shape,config.price_memory_width))
    for array in (state.sales_times,state.purchase_times,
                  state.sum_period_sales_value,state.sum_period_purchase_value):
        array.fill(0)
    model = SimulationEngine(config,source.backend,state)
    model.cycle,model.history = source.cycle,source.history
    return model


def benchmark(path, control, workers, repeats, cold_prices):
    src = source_state(path,cold_prices)
    samples = []
    parity = None
    for repeat in range(-1,repeats):
        order = ["control","candidate"]
        if repeat%2:
            order.reverse()
        pair = {k:timed_cycle(src,"optimized",control if k=="control" else None) for k in order}
        current = check(pair,workers)
        if parity is not None and current != parity:
            raise AssertionError("Inconsistent warm-up or repeat")
        parity = current
        values = {k:pair[k][2] for k in order}
        del pair
        if repeat>=0:
            samples.append(dict(first=order[0],**values,ratio=values["control"]/values["candidate"]))
        print(path,repeat,*(round(values[k],4) for k in ["control","candidate"]),flush=True)
    return dict(path=str(path),cycle=src.cycle,config=asdict(src.config),cold_prices=cold_prices,
                state_sha256=digest(path/"checkpoint_latest.npz"),
                equality=parity, trials=samples, wins=sum(t["ratio"]>1 for t in samples),
                medians={k:median(t[k] for t in samples) for k in ("control","candidate","ratio")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    parser.add_argument("--control",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--repeats",type=int,default=6)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cold-prices", action="store_true",
                        help="Use older state only as a computation fixture, zero personal history")
    args = parser.parse_args()
    if args.repeats<1 or args.workers<1:
        parser.error("Use positive repetitions and worker count")
    _worker_setup(args.workers)
    os.environ.pop("EM_PROFILE_BASKET",None)
    current = native_binary_path()
    if digest(current)==digest(args.control):
        raise ValueError("Identical binaries")
    old = read_control(args.control.resolve())
    result = dict(control=digest(args.control),candidate=digest(current),
                  workers=args.workers,priority=priority(),repeats=args.repeats,
                  scope="engine.step, optimized vs optimized; reports, checkpoint I/O and warm-up excluded",
                  panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            result["panels"].append(benchmark(path,old,args.workers,args.repeats,args.cold_prices))
            _atomic_write_json(args.out,result)


if __name__=="__main__":
    main()
