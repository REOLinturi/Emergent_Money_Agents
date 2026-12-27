"""Shadow budgets at the same private decision, never new trades or realized counterfactuals."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades, check_state
from scripts.price_material_audit import STARTS
from scripts.price_household_panel import read_panel
from scripts.price_feasibility import collect, describe
from scripts.price_work_allocation import by_group, diagnose, prior_groups, ratios
from scripts.price_welfare_audit import opening, prepare, fill_cost
from scripts.run_price_trials import configuration, decision_hashes

F = np.float32
EPS = F(1e-6)


def budgets(c, old, base, elasticity):
    # prepare() has already applied transfers with earlier actors, in trade order.
    current = old["needs_level"]
    basket = base+(current[:,None]-F(1.)).clip(min=0.)*elasticity
    time = F(c.cycle_time_budget)
    stock = old["stock"]
    speed = np.maximum(old["efficiency"],EPS)
    bid, ask = old["purchase_price"], old["sales_price"]
    last = old["purchased_last_period"]
    turnover = F(1.-c.activity_discount)
    seen = old["recent_purchases"]*turnover
    sold = old["recent_sales"]*turnover
    reference = (basket*F(c.max_needs_increase)).astype(float)
    cost0 = np.where(old["recent_purchases"]>basket,basket*bid,basket/speed)
    normal = np.cumsum(cost0,axis=1,dtype=F)[:,-1]

    def project(target, source=None, turnover_credit=False, reserve=0.):
        free = np.maximum(stock-reserve,0.)
        balance = (free-target).astype(F)
        gap = np.maximum(-balance,0.)
        cost = (np.where(last>gap, gap*bid, gap/speed)
                if source is None else fill_cost(gap,bid,speed,source))
        if turnover_credit:
            # One normal period at most, no use as own consumption at the same time.
            cost -= np.minimum(sold,np.maximum(balance,0.))*ask
        cash = np.full_like(current,time)
        for g in range(c.goods):
            cash -= cost[:,g]
        return cash

    full = project(reference)
    exact = base+(current[:,None]*F(c.max_needs_increase)-F(1.))*elasticity
    modest = base+(current[:,None]*F(c.small_needs_increase)-F(1.))*elasticity
    cases = {
        "ready":full,
        "elastic":project(exact),
        "small":project(modest),
        "split":project(reference,last),
        "typical":project(reference,seen),
        "resale":project(reference,seen,True),
        "reserve":project(reference,seen,reserve=sold),
        "own":project(reference,np.zeros_like(last)),
        "small_typical":project(modest,seen),
        "small_own":project(modest,np.zeros_like(last)),
    }
    # Use the same materials but compare a safety reserve based on total
    # replacement cost with one measured in this period's available time.
    cases["small_typical_time"] = cases["small_typical"]
    cases["small_own_time"] = cases["small_own"]
    # For the shadow experiment keep the old decision thresholds, even for
    # a different budget. Small is a sensitivity test, not a 50% authorization.
    previous = old["period_time_debt"].astype(float)
    flags = {}
    for key,cash in cases.items():
        denominator = np.full_like(normal,time) if key.endswith("_time") else normal
        level = np.divide(denominator+cash,denominator,out=np.ones_like(normal),where=denominator>EPS)
        down = (level<F(c.max_needs_reduction)) | old["period_failure"]
        high = ((previous > (1.-float(F(c.max_needs_increase)))*float(time))
                & (level>F(c.max_needs_increase)) & ~down)
        up = high | ((level>F(c.lifestyle_promotion_threshold)) & ~down)
        factor = np.where(down,F(c.max_needs_reduction),np.where(high,F(c.max_needs_increase),
                    np.where(up,F(c.small_needs_increase),F(c.small_needs_reduction))))
        if key.startswith("small"):
            factor = np.minimum(factor,F(c.small_needs_increase))
        target = np.maximum(F(1),factor*current)
        target[previous < -float(time)] = F(1)
        flags[key] = (target,cash/time,high)
    return flags


def reliance(cases,missed):
    """Does assuming repeat purchases change the choice at the same opening?"""
    low, own, _ = cases["small_own_time"]
    high, typical, _ = cases["small_typical_time"]
    moved = high>low
    return dict(n=len(own),time_saved=int((typical>own).sum()),
                time_penalty=int((typical<own).sum()),higher=int(moved.sum()),
                lower=int((high<low).sum()),unfunded_to_funded=int(((own<0)&(typical>=0)).sum()),
                total_saving=float((typical-own).sum(dtype=float)),
                saved_over_five=int(((typical-own)>.05).sum()),
                higher_with_actual_miss=int((moved&missed).sum()))


def coverage(c, old, base, elasticity):
    """Check the price-discount overlap and even the all-stock upper bound."""
    stock = old["stock"]
    level = old["needs_level"][:,None]
    need = base+(level-F(1.)).clip(min=0.)*elasticity
    raised = base+(level*F(c.small_needs_increase)-F(1.)).clip(min=0.)*elasticity
    seen = old["recent_purchases"]*F(1.-c.activity_discount)
    speed = np.maximum(old["efficiency"],EPS)
    bid = old["purchase_price"]
    cheap = (bid < F(1.)/speed) & (seen>0)
    missing = stock < raised
    prior = need.copy()
    prior[level[:,0] < F(c.small_needs_increase)] = base[level[:,0] < F(c.small_needs_increase)]
    bills = {
        "usual":np.where(old["recent_purchases"]>need,need*bid,need/speed),
        "repeat":fill_cost(prior,bid,speed,seen),
    }
    res = dict(positions=int(need.size),vacant=int(missing.sum()),discount=int(cheap.sum()),
               applicable=int((cheap&missing).sum()),any_discount=int(cheap.any(axis=1).sum()),
               any_applicable=int((cheap&missing).any(axis=1).sum()),
               higher_bid=int(((bid>F(1.)/speed)&(old["recent_purchases"]>need)).sum()),
               fully_covered=int((~missing.any(axis=1)).sum()),above_20=int((level>=20.).sum()))
    for name,b in bills.items():
        full = np.cumsum(b,axis=1,dtype=F)[:,-1]
        optimistic = (full+F(c.cycle_time_budget))/np.maximum(full,EPS)
        halt = optimistic<=F(c.lifestyle_promotion_threshold)
        res[name+"_halt"] = int(halt.sum())
        res[name+"_full_halt"] = int((halt&~missing.any(axis=1)).sum())
        res[name+"_above_20_halt"] = int((halt&(level[:,0]>=20.)).sum())
        res[name+"_cannot_jump"] = int((optimistic<=F(c.max_needs_increase)).sum())
    return res


def sample(folder, cfg, start, panel):
    e = load_checkpoint(folder/f"state_{start}")
    if e.config!=cfg or e.cycle!=start:
        raise ValueError("Wrong saved policy")
    verified = json.loads((folder/"verified.json").read_bytes())
    for k in ("metrics","prices"):
        if verified[k+"_sha256"] != digest(folder/f"{k}.jsonl"):
            raise ValueError("Changed journal")
    metrics = (folder/"metrics.jsonl").read_bytes().splitlines()
    prices = (folder/"prices.jsonl").read_bytes().splitlines()
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    obs = {}
    groups,boundary_ties = prior_groups(panel["mean"][start-20:start])
    group_stats = {k:Counter() for k in groups}
    coverage_stats = {}
    work,offers = Counter(),Counter()
    for _ in range(10):
        old = opening(e.state)
        elasticity = e.state.market.elastic_need.copy()
        m = _metrics_payload(e.step(),e)
        t = as_trades(e)
        if m!=json.loads(metrics[e.cycle-1]) or len(t)!=m["accepted_trade_count"]:
            raise ValueError(f"Non-replicated cycle {e.cycle}")
        prior = json.loads(prices[e.cycle-1])
        if any(prior[k]!=v for k,v in decision_hashes(e,t).items()):
            raise ValueError("Non-replicated decisions")
        s = e.state
        level,_ = prepare(cfg,old,s.base_need,elasticity,t)
        np.testing.assert_array_equal(level,s.needs_level)
        cases = budgets(cfg,old,s.base_need,elasticity)
        rule = cfg.experimental_surplus_rule
        key = {"ready":"ready","prudent":"small_typical_time","self-funded":"small_own_time",
               "modest":"small","split":"small_typical"}.get(rule)
        if key:
            np.testing.assert_array_equal(cases[key][0],level)
        if rule=="gradual":
            np.testing.assert_array_equal(np.minimum(cases["ready"][0],
                                         old["needs_level"]*F(cfg.small_needs_increase)),level)
        actual = s.base_need+(level[:,None]-F(1.))*elasticity
        actual[level<F(cfg.small_needs_increase)] = s.base_need[level<F(cfg.small_needs_increase)]
        detail = {}
        work.update(diagnose(cfg,old,actual,s,t,sample=detail))
        np.testing.assert_allclose(detail["living"],panel["mean"][e.cycle-1],rtol=1.e-6)
        np.testing.assert_array_equal(detail["missed"],panel["shortfall"][e.cycle-1]>.01)
        for label,values in by_group(groups,cfg.cycle_time_budget,detail).items():
            group_stats[label].update(values)
        missed = s.need.sum(axis=1,dtype=float)>.01*actual.sum(axis=1,dtype=float)
        offers.update(reliance(cases,missed))
        offers.update(coverage(cfg,old,s.base_need,elasticity))
        before = old["needs_level"]
        if cfg.experimental_consumption_rule != "proportional":
            collect(coverage_stats, detail, cfg.cycle_time_budget, level, before,
                    old["period_failure"], panel["shortfall"][e.cycle-1])
        for key,(target,margin,high) in cases.items():
            dest = obs.setdefault(key,Counter())
            up, down = target>before, target<before
            ref = cases["ready"][0]
            dest.update(n=len(before),above_ready=int((target>ref).sum()),below_ready=int((target<ref).sum()),
                        above_actual=int((target>level).sum()),below_actual=int((target<level).sum()),
                        underfunded=int((margin<0).sum()),up=int(up.sum()),down=int(down.sum()),
                        high_signal=int(high.sum()),cut=int((target<.8*before).sum()),
                        observed_gap=int(missed.sum()),lower_in_gap=int((missed&(target<level)).sum()),
                        higher_when_met=int((~missed&(target>level)).sum()),
                        affordable_but_cut=int(((margin>=0.)&(target<before)).sum()),
                        margin=float(margin.sum(dtype=float)))
    if start==490:
        check_state(e,folder)
    return obs,work,offers,dict(ties=boundary_ties,
        affordability=describe(coverage_stats) if coverage_stats else None,
        stats={k:{field:v/10 for field,v in d.items()} for k,d in group_stats.items()})


def audit(root,seed,arm):
    cfg = configuration(seed,arm)
    folder = root/f"{seed}_{arm}"
    panel,merged,labor = {},{},{}
    manifest = json.loads((folder/"verified.json").read_bytes())
    outcomes = read_panel(folder,manifest["outcomes"],500,cfg.population)
    total,offers = Counter(),Counter()
    for i in STARTS:
        cases, work, differential,groups = sample(folder,cfg,i,outcomes)
        offers.update(differential)
        panel[i],labor[i] = cases,dict(counts=work,shares=ratios(work),reliance=differential,groups=groups)
        total.update(work)
        for label, stats in cases.items():
            merged.setdefault(label,Counter()).update(stats)
        if work["viable_after_with_fallback"]:
            raise ValueError(f"Trained production still possible at {seed}, {arm}, {i}: {work}")
    return dict(cases=merged,windows=panel,work=labor,work_counts=total,work_shares=ratios(total),
                reliance=offers,verified=digest(folder/"verified.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    report = dict(script=digest(Path(__file__)),binary=digest(native_binary_path()),
                  work_audit=digest(Path(__file__).with_name("price_work_allocation.py")),
                  affordability_audit=digest(Path(__file__).with_name("price_feasibility.py")),
                  seeds=args.seeds,arms=args.arms,trials={},
                  note="Same opening; conditional proposals only. Small uses a small hike, never 50%. "
                       "Time uses one time budget as denominator. Fixed 10/80/10 groups ranked by prior "
                       "20-period mean. Direct work saved excludes payment. Exposure compares time required "
                       "after taking own stock with time available, excluding a +/-1e-5 band. Recovered means "
                       "the residual after buying is strictly affordable. No causal inference or counterfactual trade.")
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                result = audit(args.root,seed,arm)
                report["trials"][f"{seed}_{arm}"] = result
                _atomic_write_json(args.out,report)
                print(seed,arm,*(round(v["up"]/v["n"],4) for v in result["cases"].values()),flush=True)
