"""Audit selected 10k retail search steps against full search and individual material accounts."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.consumption_metrics import actual_basket
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import compare, FIELDS
from scripts.benchmark_basket_production import clone
from scripts.benchmark_price_search import priority
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config
from scripts.price_material_audit import audit, flows, allocation, EPS
from scripts.price_scale_panel import load
from scripts.run_price_trials import decision_hashes

F = np.float32
FILES = ("price_material_audit.py","audit_price_search.py","benchmark_basket_production.py",
         "mature_capture.py","measure_price_cycles.py","price_scale_panel.py",Path(__file__).name)


def consumption(initial, stock, supply, spoilage, changes):
    """Alternative reconstruction; no targets, intended purchases or unmet amounts."""
    return initial + changes + supply.astype(float) - spoilage - stock


def reconstruct(c, previous, skill, target, base, trades):
    """Reconstruct the physical inflow before a leftover smaller than a lot was discarded."""
    delta, opening = flows(previous,trades)
    stock = np.minimum(opening,target)
    remaining = target-stock.astype(F)
    direct = np.zeros_like(previous)
    for_me = ~trades["inventory"]
    pos = (trades["actor"][for_me], trades["x"][for_me])
    net = trades["x_net"][for_me]
    np.add.at(direct,pos,net)
    np.subtract.at(remaining,pos,net.astype(F))
    remaining[(direct>0)&(remaining<F(c.min_trade_quantity))] = 0.
    production = allocation(remaining,base,target,np.maximum(skill,EPS),F(c.cycle_time_budget),False)[0]
    return stock+direct+production, delta


def outcomes(q, base, target):
    if (q.shape!=base.shape or target.shape!=base.shape or q.ndim!=2
            or np.any(base<=0) or not np.isfinite([q,base,target]).all() or np.any(q<0)
            or np.any(target<base)):
        raise ValueError("Nonpositive base, invalid dimensions or physical consumption")
    achieved = q.sum(axis=1,dtype=float)
    planned = target.sum(axis=1,dtype=float)
    living = achieved / base.sum(axis=1,dtype=float)
    fixed = np.min(q/base,axis=1)
    missed = achieved < .99*planned
    basic = (q < .99*base).any(axis=1)
    return dict(mean=float(living.mean()),median=float(np.median(living)),
                p10=float(np.quantile(living,.1)),fixed=float(np.median(fixed)),
                missing=int(basic.sum()),target=int(missed.sum()),
                both=int((missed & basic).sum()),
                hidden_by_volume=int((basic & (living>=1)).sum()))


def check_material(engine, initial, skill, trades, payload):
    c, s = engine.config, engine.state
    proof = audit(c,initial,skill,s,trades)
    target, booked = actual_basket(s,engine.backend,c)
    physical, delta = reconstruct(c,initial,skill,target,s.base_need,trades)
    material = consumption(initial,s.stock,s.produced_this_period,s.spoilage,delta)
    residual = np.abs(physical-material)
    limit = 1.e-5+2.e-6*(s.produced_this_period.astype(float)+s.spoilage)
    if np.any(residual>limit):
        raise ValueError("Independent stock, production and receipt accounts do not balance")
    result = dict(recorded=outcomes(booked,s.base_need,target),
                  delivered=outcomes(physical,s.base_need,target),
                  published=dict(median=payload["living_standard_median"],
                                 fixed=payload["fixed_basket_living_standard_median"],
                                 aspiration_risk=payload["aspiration_shortfall_share"]))
    if (proof["physical"]!=float(physical.sum()) or proof["booked"]!=float(booked.sum())
            or proof["unmet_base"]!=result["delivered"]["missing"]
            or proof["reported_base"]!=result["recorded"]["missing"]
            or proof["meets_sum_not_base"]!=result["delivered"]["hidden_by_volume"]):
        raise ValueError("Material and individual counts differ")
    return dict(**result,balance=proof)


def check_one(path, k, trial, logs):
    ref = load_checkpoint(path)
    if (ref.config!=scaled_config(2039,"retail",10000,100,100)
            or k!=ref.cycle or not 1<=k<=len(logs)):
        raise ValueError("Requires the verified retail continuation")
    live = clone(ref)
    initial, skill = ref.state.stock.copy(),ref.state.efficiency.copy()
    ref._inventory_choice_stride = live._inventory_choice_stride = 1_000_000
    choice = compare(ref,live,8)
    trades = as_trades(live)
    settlement = decision_hashes(live,trades)
    if (settlement != decision_hashes(ref,as_trades(ref)) or len(trades)!=choice["accepted"]
            or not choice["live"] or choice["cycle"]!=k+1):
        raise ValueError("Transaction histories or prices differ")
    metrics = _metrics_payload(live.history[-1],live)
    if k<len(logs) and metrics!=logs[k]:
        raise ValueError("Historical report changed")
    if k==len(logs) and digest(path/"checkpoint_latest.npz")!=trial["state_sha256"]:
        raise ValueError("Different initial arrays for terminal replay")
    result = check_material(live,initial,skill,trades,metrics)
    print(k+1,len(trades),result["recorded"]["missing"],result["delivered"]["missing"],flush=True)
    return dict(path=str(path),source_sha256=digest(path/"checkpoint_latest.npz"),
                config=asdict(live.config),start=k,cycles=[choice],previous_report=k<len(logs),
                outcomes=result,settlements=settlement,report=metrics)


def run(source, starts, out):
    if (not starts or len(set(starts))!=len(starts) or out.exists()
            or priority()!=64 or os.environ.get("EM_PRICE_LIVE")!="1"):
        raise ValueError("Expected distinct checkpoints, Idle priority and a new output file")
    trial, logs, _ = load(source)
    if trial["native"]!=digest(native_binary_path()) or trial["workers"]!=8:
        raise ValueError("Unexpected binary or worker count")
    result = dict(native=trial["native"], fields=FIELDS, priority=priority(),workers=8,panels=[],
                  source=digest(source),methods={k:digest(Path(__file__).with_name(k)) for k in FILES})
    for k in starts:
        path = Path(trial["directory"])/f"state_{k}"
        result["panels"].append(check_one(path,k,trial,logs))
    _atomic_write_json(out,result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("experiment_results/price_target_fast.json"))
    p.add_argument("--starts",nargs="+",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    os.environ.pop("EM_PROFILE_BASKET",None)
    with AwakeGuard():
        run(args.source,args.starts,args.out)
