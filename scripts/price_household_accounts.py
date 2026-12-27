"""Audit earlier retail scarcity at fixed trades, then replay each policy separately.

Selected checkpoints only. No replacement of published metrics or checkpoint files.
"""
import argparse
from dataclasses import replace
import hashlib
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.consumption_metrics import actual_basket
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import compare, step
from scripts.benchmark_basket_production import clone
from scripts.benchmark_price_search import priority, check_live
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config
from scripts.price_material_audit import audit, allocation, flows, EPS
from scripts.price_target_material import outcomes
from scripts.price_verified import ENDPOINTS, read
from scripts.run_price_trials import decision_hashes

F = np.float32
ARMS = ("proportional","residual","baseline")
FILES = (Path(__file__).name,"price_material_audit.py","price_target_material.py","price_verified.py",
         "audit_price_search.py","run_price_trials.py")


def household(base, target, from_stock, direct, pending, speed, budget, min_lot):
    """What each person could cover with the SAME incoming goods and own work.

    No simultaneous policy is inferred. Time allocated differently here could crowd
    out surplus production. Full replays below include that feedback.
    """
    if (any(r.shape!=base.shape or not np.isfinite(r).all()
            for r in (base,target,from_stock,direct,pending,speed))
            or np.any(base<=0) or np.any(speed<=0) or np.any(target<base)
            or np.any(from_stock<0) or np.any(direct<0) or budget<=0 or min_lot<=0):
        raise ValueError("Invalid working budget or purchase")
    pending = np.maximum(0.,pending)
    rounded = np.where((direct>0)&(pending<F(min_lot)),pending,0.)
    received = from_stock + direct
    # Compute leftover basic work independently of the need ledger's rounding.
    needed = (np.maximum(0.,base-received)/speed).sum(axis=1)
    simulated, worker = {}, {}
    for rule in ARMS:
        rest = pending-rounded if rule=="proportional" else pending
        q, _, _, short, spent = allocation(rest,base,target,speed,F(budget),rule=="baseline")
        simulated[rule] = received+q
        worker[rule] = dict(time=float(spent.sum()),limited=int(short.sum()))
    return simulated, worker, needed, rounded


def details(base, target, stock, direct, speed, plan, booked, needed, rounded, budget):
    old = plan["proportional"]
    cutoff = F(.99)*base
    missing, reported = old<cutoff, booked<cutoff
    actual = missing.any(axis=1)
    hidden = actual & ~reported.any(axis=1)
    fixed = {k:(q<cutoff).any(axis=1) for k,q in plan.items()}
    funding = np.maximum(0.,base-old)/speed
    records = []
    for i in np.flatnonzero(actual | reported.any(axis=1)):
        cells = []
        for j in np.flatnonzero(missing[i]|reported[i]):
            cells.append(dict(good=int(j),base=float(base[i,j]),target=float(target[i,j]),
                              stock=float(stock[i,j]),purchase=float(direct[i,j]),
                              unmade=float(rounded[i,j]),booked=float(booked[i,j]),
                              physical={k:float(q[i,j]) for k,q in plan.items()},
                              speed=float(speed[i,j])))
        records.append(dict(person=int(i), hidden=bool(hidden[i]), basic_time=float(needed[i]),
                            budget=float(budget), lost_time_value=float(funding[i].sum()),
                            covered_by_residual=not bool(fixed["residual"][i]),
                            covered_by_baseline=not bool(fixed["baseline"][i]), cells=cells))
    return dict(records=records, hidden=int(hidden.sum()), hidden_cells=int((missing & ~reported).sum()),
                time_for_basics=int((actual & (needed<=budget)).sum()),
                fixed_by_residual=int((actual & ~fixed["residual"]).sum()),
                added_by_residual=int((~actual & fixed["residual"]).sum()),
                fixed_by_baseline=int((actual & ~fixed["baseline"]).sum()),
                total_shortfall_time=float(funding[actual].sum()))


def local(c, skill, initial, target, base, trades, booked):
    _, opening = flows(initial,trades)
    stock = np.minimum(opening,target)
    pending = target-stock.astype(F)
    direct = np.zeros_like(initial)
    take = ~trades["inventory"]
    cells = trades["actor"][take], trades["x"][take]
    amounts = trades["x_net"][take]
    np.add.at(direct,cells,amounts)
    np.subtract.at(pending,cells,amounts.astype(F))
    speed = np.maximum(skill,EPS)
    simulated, work, needed, residual = household(
        base,target,stock,direct,pending,speed,c.cycle_time_budget,c.min_trade_quantity)
    extra = {}
    if c.experimental_consumption_rule=="proportional":
        extra = dict(
            fixed_trade={k:dict(**outcomes(q,base,target), **work[k]) for k,q in simulated.items()},
            details=details(base,target,stock,direct,speed,simulated,booked,needed,residual,c.cycle_time_budget))
    return outcomes(simulated[c.experimental_consumption_rule],base,target),extra


def replay_rule(path, rule, control, full):
    source = load_checkpoint(path)
    c = source.config
    if c!=scaled_config(2039,"retail",10000,100,100) or source.cycle!=control["start"]:
        raise ValueError("Different source configuration")
    cfg = replace(c, experimental_consumption_rule=rule)
    engine = SimulationEngine(cfg, source.backend, source.state)
    engine.cycle, engine.history = source.cycle, list(source.history)
    initial, skill = engine.state.stock.copy(),engine.state.efficiency.copy()
    engine._inventory_choice_stride = 1_000_000
    if full:
        other = clone(engine)
        other._inventory_choice_stride = engine._inventory_choice_stride
        proof = compare(other,engine,8)
        code = proof["trace_sha256"]
        del other
    else:
        _, trace = step(engine,"optimized",8)
        code = hashlib.sha256(memoryview(trace).cast("B")).hexdigest()
    if not check_live(engine):
        raise ValueError("Unexpected fallback")
    trades = as_trades(engine)
    evidence = decision_hashes(engine,trades)
    published = _metrics_payload(engine.history[-1],engine)
    target, booked = actual_basket(engine.state,engine.backend,cfg)
    accounting = audit(cfg,initial,skill,engine.state,trades)
    row, more = local(cfg,skill,initial,target,engine.state.base_need,trades,booked)
    if row["missing"]!=accounting["unmet_base"]:
        raise ValueError("Allocation and physical accounts differ")
    if rule=="proportional":
        if (row!=control["outcomes"]["delivered"] or published!=control["report"]
                or accounting!=control["outcomes"]["balance"]
                or evidence!=control["settlements"] or code!=control["cycles"][0]["trace_sha256"]
                or more["details"]["hidden"]!=accounting["concealed_base"]):
            raise ValueError("Original trace or household counts changed")
    return dict(rule=rule,attempts=published["proposed_trade_count"],trades=len(trades),
                report=published,decisions=evidence,trace=code,actual=row,ledger=accounting,
                reference_rechecked=full, **more)


def run(root):
    file = root/"price_verified_3000.json"
    previous = read(file)
    if (priority()!=64 or previous["native"]!=digest(native_binary_path()) or previous["last"]!=3000
            or os.environ.get("EM_PRICE_LIVE")!="1" or
            previous["script"]!=digest(Path(__file__).with_name("price_verified.py"))):
        raise ValueError("Unverified environment")
    rows = []
    for last in ENDPOINTS:
        path = root/f"price_target_material_{last}.json"
        data = read(path)
        if (previous["sources"][path.name]!=digest(path) or data["native"]!=previous["native"]
                or any(digest(Path(__file__).with_name(k))!=v for k,v in data["methods"].items())):
            raise ValueError("Replay input changed")
        for control in data["panels"]:
            origin = Path(control["path"])
            if digest(origin/"checkpoint_latest.npz")!=control["source_sha256"]:
                raise ValueError("Stale original checkpoint")
            k = control["start"]
            runs = {r:replay_rule(origin,r,control,k==3000 and r!="proportional") for r in ARMS}
            print(k+1,[(v["ledger"]["reported_base"],v["actual"]["missing"]) for v in runs.values()],
                  flush=True)
            rows.append(dict(cycle=k+1,arms=runs))
    if [r["cycle"] for r in rows]!=[101,201,251,501,1001,2001,3001]:
        raise ValueError("Different audit dates")
    _atomic_write_json(root/"price_household_accounts.json",dict(source=digest(file),panels=rows,
                       native=previous["native"],methods={k:digest(Path(__file__).with_name(k)) for k in FILES}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    opt = p.parse_args()
    _worker_setup(8)
    os.environ.pop("EM_PROFILE_BASKET",None)
    with AwakeGuard():
        run(opt.results)
