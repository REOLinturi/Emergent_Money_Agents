"""Audit consumption, independently of the closing unmet-demand array.

Use the initial and final stocks, actual net receipts and gross debits on
both sides of every trade, production and spoilage. Also reconstruct the
last-mile production decision in the actor's original private time budget.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.config import BUFFER_RULES, PROPOSAL_RULES
from scripts.price_welfare_audit import fill_cost
from emergent_money.long_run import _metrics_payload, load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades, check_state
from scripts.replay_personal_prices import STARTS
from scripts.run_price_trials import configuration, decision_hashes

F = np.float32
EPS = F(1e-6)


def flows(initial, t):
    """Delta of goods owned including direct consumption; stock at the start of the own turn."""
    a,b,x,y = (t[k] for k in ("actor","peer","x","y"))
    if np.any(a==b) or np.any(a[1:] < a[:-1]):
        raise ValueError("Requires serial actor turns")
    opening = initial.copy()
    delta = np.zeros_like(initial)
    for i,g,v in ((a,x,t["x_net"]),(a,y,-t["y_gross"]),
                  (b,x,-t["x_gross"]),(b,y,t["y_net"])):
        np.add.at(delta,(i,g),v)
    pre = a < b
    np.add.at(opening,(b[pre].repeat(2),np.column_stack((x[pre],y[pre])).ravel()),
              np.column_stack((-t["x_gross"][pre],t["y_net"][pre])).ravel())
    if (opening < 0.).any():
        raise ValueError("Negative opening stock")
    return delta, opening


def allocation(remaining, base, demand, speed, budget, protect):
    """Replay the allocation; sort each shortfall into own baseline and other wants."""
    unit_time = remaining/speed
    total = np.cumsum(unit_time,axis=1,dtype=F)[:,-1]
    ration = np.ones_like(total)
    short = total > F(budget)+EPS
    ration[short] = F(budget)/total[short]
    ration[total<=EPS] = 0.
    produce = remaining*ration[:,None]
    basic = np.minimum(base, np.maximum(remaining.astype(float)-(demand-base),0.))
    extra = remaining-basic
    time_basic = (basic/speed).sum(axis=1)
    time_extra = (extra/speed).sum(axis=1)
    def share(time,available):
        return np.divide(available,time,where=time>0,out=np.ones_like(time)).clip(0,1)
    if protect:
        first = share(time_basic,budget)
        rest = share(time_extra,budget-time_basic)
        produce[short] = (basic*first[:,None]+extra*rest[:,None])[short].astype(F)
    spent = (produce.astype(float)/speed).sum(axis=1)
    need_time = (remaining.astype(float)/speed).sum(axis=1)
    # The simulation sums the original time in f32, including at the boundary.
    np.testing.assert_allclose(spent, np.minimum(budget,need_time), rtol=8e-6,atol=2e-6)
    return produce,basic,time_basic,short,spent


def cost_changes(c, previous, base, elasticity):
    """Marginal response to a free minimum lot with unchanged prices and beliefs."""
    stock,levels,sales,purchases,bids,speeds,*recent = previous
    rule = getattr(c,"experimental_surplus_rule","legacy")
    reserve = 0.
    if getattr(c,"experimental_surplus_rule","legacy").endswith("working"):
        reserve = (sales*F(1.-c.activity_discount)).astype(float)
    demand = base+(levels[:,None]-F(1)).clip(min=0)*elasticity
    want = demand*F(c.max_needs_increase)
    if rule in PROPOSAL_RULES:
        want = base+(levels[:,None]*F(c.small_needs_increase)-F(1))*elasticity
    def cost(inventory):
        # An extra lot may still be entirely inside the working reserve.
        available = (inventory-reserve).clip(min=0.)
        gap = (want.astype(float)-available).astype(F).clip(min=0.)
        speed = np.maximum(speeds,EPS)
        if rule in PROPOSAL_RULES and rule!="modest":
            seen = recent[0]*F(1.-c.activity_discount)
            charge = (gap/speed if rule in ("self-funded",*BUFFER_RULES) else fill_cost(gap,bids,speed,seen))
            return charge, np.zeros_like(gap,dtype=bool), gap
        choice = purchases>gap
        return np.where(choice,gap*bids,gap/speed), choice, gap
    old,bought,deficits = cost(stock)
    more,after,_ = cost(stock+c.min_trade_quantity)
    penalty = (more-old).clip(min=0.)
    switches = ~bought & after & (deficits>0.)
    if np.any((penalty>0.) & ~switches):
        raise ValueError("Cost increased with no valuation switch")
    return dict(deficit_cells=int((deficits>0).sum()),deficit_switched=int(switches.sum()),
                deficit_increasing=int((penalty>0).sum()),deficit_people=int((penalty>0).any(axis=1).sum()),
                deficit_penalty=float(penalty.sum(dtype=float)),max_deficit_penalty=float(penalty.max()))


def audit(c,initial,efficiency,s,t,prior=None):
    if initial.dtype != np.float64 or not c.basic_round_elastic or c.legacy_extra_demand_round:
        raise ValueError("Requires precise inventories and one elastic demand round")
    mode = getattr(c,"experimental_consumption_rule","proportional")
    base = s.base_need
    effective = base+(s.needs_level[:,None]-F(1)).clip(min=0)*s.market.previous_elastic_need
    target = effective.copy()
    low = s.needs_level<F(c.small_needs_increase)
    target[low] = base[low]
    budget = F(c.cycle_time_budget)
    speed = np.maximum(efficiency,EPS)
    delta,opening = flows(initial,t)
    extra = {}
    if prior is not None:
        levels,sales,purchases,bids,*recent = prior
        pre = t["actor"]<t["peer"]
        np.add.at(sales,(t["peer"][pre],t["x"][pre]),t["x_gross"][pre].astype(F))
        if recent:
            np.add.at(recent[0],(t["peer"][pre],t["y"][pre]),t["y_net"][pre].astype(F))
        extra = cost_changes(c,(opening,levels,sales,purchases,bids,speed,*recent),base,
                             s.market.previous_elastic_need)
    taken = np.minimum(opening,target)
    pending = target-taken.astype(F)
    direct = np.zeros_like(initial)
    own = ~t["inventory"]
    cells = (t["actor"][own],t["x"][own])
    np.add.at(direct,cells,t["x_net"][own])
    np.subtract.at(pending,cells,t["x_net"][own].astype(F))
    # A sub-lot already present before any trade was never rounded off.
    touched = direct>0
    crumbs = np.where(touched & (pending<F(c.min_trade_quantity)),pending.clip(min=0),0)
    if mode=="proportional":
        pending[touched & (pending<F(c.min_trade_quantity))] = 0
    else:
        np.maximum(pending,0,out=pending)
    produce,basic,basic_time,short,spent = allocation(
        pending,base,target,speed,budget,mode=="baseline")
    unmet = pending-produce
    np.testing.assert_allclose(unmet,s.need,rtol=3e-6,atol=2e-5)
    physical = taken+direct+produce
    available = initial+delta+s.produced_this_period.astype(float)-s.spoilage-s.stock
    # Production may combine multiple large lots in a float32 report field.
    allowance = 1e-5+2.e-6*(s.produced_this_period.astype(float)+s.spoilage)
    error = np.abs(physical-available)
    if (error>allowance).any():
        i,j = np.unravel_index((error/allowance).argmax(),error.shape)
        raise ValueError(f"Unbalanced consumption: {(i,j)} physical={physical[i,j]} "
                         f"material={available[i,j]} allowance={allowance[i,j]}")
    booked = target.astype(float)-s.need
    under = (physical < .99*base).any(axis=1)
    reported = (booked < .99*base).any(axis=1)
    adequate = basic_time<=budget
    if mode=="baseline" and (under & adequate).any():
        raise ValueError("An affordable basic need was rationed")
    claimed = crumbs if mode=="proportional" else 0
    missing = booked-physical
    np.testing.assert_allclose(missing,claimed+np.zeros_like(target),rtol=0,
                               atol=1e-6+3.e-6*float(target.max()))
    total_work = (s.produced_this_period.astype(float)/speed).sum(axis=1)
    if np.any(spent>total_work+1.e-5*float(budget)):
        raise ValueError("Own consumption uses more than recorded production")
    levels = target.sum(axis=1,dtype=float) / base.sum(axis=1,dtype=float)
    spending = spent/float(budget)
    # The quote gate still uses the continuous level, even below activation.
    threshold = effective + F(1.)
    known = opening > threshold
    known_subtract = (opening-taken) > threshold
    return dict(**extra,people=len(initial),cells=int(target.size),stock=float(taken.sum()),
                work=float(total_work.sum()),own_work=float(spent.sum()),time_budget=float(budget)*len(initial),
                direct_people=int((direct>0.).any(axis=1).sum()),own_half=int((spending>.5).sum()),
                own_nine_tenths=int((spending>.9).sum()),work_other=float((total_work-spent).sum()),
                full_from_store=int((taken==target).all(axis=1).sum()),
                available_before=int(known.sum()),available_after=int(known_subtract.sum()),
                no_payment_after=int((~known_subtract.any(axis=1)).sum()),
                baseline_target=int((levels<=1.00001).sum()),
                direct=float(direct.sum()),production=float(produce.sum(dtype=float)),
                physical=float(physical.sum()),booked=float(booked.sum()),rounded=float(crumbs.sum(dtype=float)),
                sub_lots=int((crumbs>0).sum()),short_time=int(short.sum()),
                unmet_base=int(under.sum()),reported_base=int(reported.sum()),
                concealed_base=int((under & ~reported).sum()),
                meets_sum_not_base=int((under & (physical.sum(axis=1)>=base.sum(axis=1))).sum()),
                under_with_time=int((under & adequate).sum()),max_balance=float(error.max()),
                max_balance_share=float((error/allowance).max()),max_excess=float((spent-budget).max(initial=0)),
                max_unfunded=float(missing.max(initial=0)),budget=float(budget))


def sample(root, seed, arm, n):
    d = root/f"{seed}_{arm}"
    e = load_checkpoint(d/f"state_{n}")
    if e.config!=configuration(seed,arm) or e.cycle!=n:
        raise ValueError("Wrong saved policy")
    verified = json.loads((d/"verified.json").read_bytes())
    for k in ("metrics","prices"):
        if verified[k+"_sha256"] != digest(d/f"{k}.jsonl"):
            raise ValueError("Changed journal")
    metrics = (d/"metrics.jsonl").read_bytes().splitlines()
    prices = (d/"prices.jsonl").read_bytes().splitlines()
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    obs = []
    for _ in range(10):
        stock,speed = e.state.stock.copy(),e.state.efficiency.copy()
        prior = tuple(getattr(e.state,k).copy() for k in (
            "needs_level","recent_sales","purchased_last_period","purchase_price","recent_purchases"))
        m = _metrics_payload(e.step(),e)
        t = as_trades(e)
        if m!=json.loads(metrics[e.cycle-1]) or len(t)!=m["accepted_trade_count"]:
            raise ValueError(f"Non-replicated cycle {e.cycle}")
        record = json.loads(prices[e.cycle-1])
        if any(record[k]!=v for k,v in decision_hashes(e,t).items()):
            raise ValueError("Non-replicated decisions")
        obs.append(audit(e.config,stock,speed,e.state,t,prior))
    if n==490:
        check_state(e,d)
    return obs


def summarize(rows):
    out = Counter()
    for r in rows:
        for k,v in r.items():
            if k.startswith("max_") or k=="budget":
                out[k] = max(out[k],v)
            else:
                out[k] += v
    return dict(out)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--starts",nargs="+",type=int,default=STARTS)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    report = dict(binary=digest(native_binary_path()),script=digest(Path(__file__)),
                  starts=args.starts,seeds=args.seeds,arms=args.arms,trials={})
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                rows = {n:s for start in args.starts for n,s in enumerate(
                        sample(args.root,seed,arm,start),start+1)}
                summary = summarize(rows.values())
                print(seed,arm,*(summary[k] for k in ("people","sub_lots","rounded","reported_base",
                                                       "unmet_base","concealed_base","under_with_time")))
                report["trials"][f"{seed}_{arm}"] = dict(summary=summary,cycles=rows)
                _atomic_write_json(args.out,report)
