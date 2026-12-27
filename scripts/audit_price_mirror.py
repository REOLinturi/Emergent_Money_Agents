"""Audit only the isolated mirror build. Compare full search inside each turn order."""
import argparse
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
from scripts.run_price_trials import decision_hashes


def inspect_order(actors, n, reverse):
    if (actors.ndim != 1 or not np.isfinite(actors).all() or
            not np.equal(actors, actors.astype(np.int64)).all() or
            np.any(actors<0) or np.any(actors>=n)):
        raise ValueError("Invalid actor IDs")
    diff = np.diff(actors.astype(np.int64))
    if (diff>0 if reverse else diff<0).any():
        raise ValueError("Wrong turn order")


def step(e, reverse, mode):
    if reverse:
        e._audit_reverse_turns=True
    e._inventory_choice_stride=1_000_000
    e._trace_price_attempts=True
    old=e.state.stock.copy()
    os.environ["EM_NATIVE_BASKET_SEARCH"]=mode
    snap=e.step()
    details=e._native_basket_execution
    if (details["selected"]!=mode or details["rayon_workers"]!=8 or
            details["live"]!=(mode=="optimized") or
            (getattr(e,"_mirrored_turn_cycle",None)==e.cycle)!=reverse):
        raise ValueError(f"Incorrect driver: {details}")
    trades=as_trades(e)
    attempts=e._price_attempts.reshape(-1,len(FIELDS))
    inspect_order(attempts[:,0],e.config.population,reverse)
    inspect_order(trades["actor"],e.config.population,reverse)
    if snap.accepted_trade_count!=len(trades) or snap.proposed_trade_count!=len(attempts):
        raise ValueError("Missing attempts / trades")
    _, check=account(e.config,e.state,old,trades,reverse=reverse)
    ok=health_checks(e)
    if ok["nonfinite_fields"] or ok["minimum_stock"]<0. or ok["retailer_negative_margin_count"]:
        raise ValueError("Invalid stock, price or floating point state")
    return snap,attempts,trades,_metrics_payload(snap,e),check,decision_hashes(e,trades)


def compare_trace(src, reverse, count):
    a,b=clone(src),clone(src)
    records=[]
    for _ in range(count):
        ref=step(a,reverse,"reference")
        fast=step(b,reverse,"optimized")
        assert_decisions(ref[1],fast[1])
        np.testing.assert_array_equal(ref[2],fast[2],strict=True)
        if ref[0]!=fast[0] or ref[3:]!=fast[3:] or any(getattr(a,k)!=getattr(b,k) for k in COUNTERS):
            raise ValueError("Mismatch in publication, metrics or counters")
        x=dict(array_fields(a.state))
        y=dict(array_fields(b.state))
        if x.keys()!=y.keys():
            raise ValueError("Different simulation arrays")
        for k,r in x.items():
            np.testing.assert_array_equal(r,y[k],strict=True,err_msg=k)
        records.append(dict(cycle=b.cycle, match=True, actors=len(np.unique(ref[1][:,0])),
                            attempts=len(ref[1]), settled=len(ref[2]), arrays=len(x),
                            metrics=len(ref[3]),decisions=ref[-1]))
    return records


def verify(src, count):
    original=compare_trace(src,False,count)
    reversed_turns=compare_trace(src,True,count)
    if not any(w["actors"]>1 for w in reversed_turns):
        raise ValueError("Expected multiple trading actors")
    return dict(cycle=src.cycle,policy=src.config.experimental_consumption_rule,
                population=src.config.population,goods=src.config.goods,
                ordinary=original,mirrored=reversed_turns)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    args=p.parse_args()
    _worker_setup(8)
    dll=native_binary_path()
    report=dict(method=digest(Path(__file__)),native=digest(dll),priority=priority(),
                switch=digest(Path(__file__).with_name("price_reverse_turns.patch")),cases={})
    with AwakeGuard():
        for arm in ("buffer-hold","stocked-hold"):
            e=SimulationEngine.create(scaled_config(2129,arm,80,12,16))
            report["cases"][arm]=verify(e,16)
            print(arm,"small orders matched",flush=True)
        for folder in args.checkpoints:
            report["cases"][folder.as_posix()]=verify(load_checkpoint(folder),1)
            print(folder, "mature orders matched",flush=True)
    _atomic_write_json(args.out,report)


if __name__=="__main__":
    main()
