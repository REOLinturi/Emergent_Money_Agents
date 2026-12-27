"""What can one's own shelf tell about the next four turns? Read-only V trials."""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority
from scripts.mature_capture import as_trades, check_state
from scripts.observe_price_chains import history
from scripts.price_assortment_budgets import EPS, F, INITIAL
from scripts.price_ladder import evaluate, funded, analyze
from scripts.price_ladder_followup import HORIZON, check_actual, follow, read_records
from scripts.price_material_audit import flows
from scripts.price_sale_days import END, FIRST, verify
from scripts.run_price_trials import decision_hashes

LAG = 4
WEIGHT = 20.
SEEDS = (2129, 2131)
RATES = {"drain_01": .01, "drain": .05, "drain_10": .10}
FLAGS = ("blocked", "time", *RATES)
EVENTS = ("lost", "missed", "deep")
COMBINED = ("time_drain",)
FILES = (Path(__file__).name, "price_network_accounts.py", "price_material_audit.py",
         "price_sale_days.py", "price_ladder_followup.py")


def requirement(speed, inventory, wanted, budget):
    """Cost of the missing portion only, in periods of the agent's own time."""
    if (speed.shape != inventory.shape or wanted.shape != speed.shape or budget <= 0
            or np.any(inventory < 0.) or not np.isfinite(inventory).all()):
        raise ValueError("Invalid shelf comparison")
    return 1. - funded(speed, inventory, wanted, budget).astype(float)/budget


def shelves(c, opening, base, elasticity, trades, days, choices):
    """Queue contains earlier pre-turn inventories, never a later actor's actions."""
    _, stock = flows(opening["stock"], trades)
    level = choices["level"]
    current = base + (level[:, None]-F(1))*elasticity
    low = level < F(c.small_needs_increase)
    current[low] = base[low]
    proposed = base + (level[:, None]*F(c.small_needs_increase)-F(1))*elasticity
    reserve = proposed + (F(c.lifestyle_promotion_threshold)-F(1))*current
    speed = np.maximum(opening["efficiency"], EPS)
    budget = F(c.cycle_time_budget)
    np.testing.assert_array_equal(requirement(speed, stock, proposed, budget), choices["expense"])
    paid = requirement(speed, stock, reserve, budget)
    if np.any((paid>1.) & (choices["next_level"]>level)):
        raise ValueError("Missing reserve for an actual promotion")
    prior = requirement(speed, days[0], reserve, budget) if len(days) == LAG else None
    days.append(stock)
    return paid, prior


def event_panel(decisions, costs, consumed, targets):
    """All windows are backward-looking up to the decision; losses only use future turns."""
    old, new = decisions["level"], decisions["next_level"]
    if (consumed.shape != targets.shape or consumed.shape != old.shape or old.ndim != 2
            or len(old) <= LAG+HORIZON or len(costs) != len(old)
            or not np.array_equal(old[1:],new[:-1]) or np.any(consumed < .9999)
            or np.any(consumed > targets+1.e-6)
            or any((prior is None) != (k<LAG) for k,(_,prior) in enumerate(costs))):
        raise ValueError("Wrong shelf or target horizon")
    position = slice(LAG,-HORIZON)
    mass = np.stack([r[0] for r in costs[position]])
    prev = np.stack([r[1] for r in costs[position]])
    eligible = new[position] > old[position]
    day, person = np.nonzero(eligible)
    index = day + LAG
    if not len(day):
        raise ValueError("No complete promotions")
    level = old[index,person]
    work = mass[day,person]
    change = work-prev[day,person]
    if (work.min() < 0. or work.max() > 1. or level.min() < 1.
            or not np.isfinite([level,work,change]).all()):
        raise ValueError("Invalid pre-turn work requirement")
    # Include 1.0 in the top quintile of the fixed time budget (not empirical quantiles).
    cell = np.floor(np.log2(level.astype(float))).astype(int)*5 + np.minimum((5*work).astype(int),4)
    future = index[:,None]+np.arange(1,HORIZON+1)
    actual = consumed[future, person[:,None]]
    desired = targets[future, person[:,None]]
    first = np.cumsum(eligible, axis=0)[day,person] == 1
    factors = dict(blocked=decisions["blocked"][index,person],
                   time=~decisions["step_50_margin_50"][index,person],
                   **{k:change>v for k,v in RATES.items()})
    if (np.any(factors["blocked"] & ~factors["time"]) or first.sum()!=len(np.unique(person))
            or not np.isfinite([actual,desired]).all()):
        raise ValueError("Cannot reconcile lagged observations")
    return dict(first=first, day=FIRST+index, person=person, cell=cell, level=level,
                work=work, change=change, **factors,
                lost=np.any(actual < .99*targets[index,person,None],axis=1),
                missed=np.any(actual < .99*desired,axis=1), deep=np.any(actual < .8*desired,axis=1))


def count(rows, at):
    return int(np.count_nonzero(rows & at))


def fraction(n,d):
    return float(n/d) if d else None


def contrasts(cell,flag,event,minimum=10):
    """Raw warnings and overlap-weighted risk gaps within comparable situations."""
    if (len(cell)==0 or not cell.shape==flag.shape==event.shape or cell.ndim!=1
            or any(k.dtype!=bool for k in (flag,event)) or np.any(cell<0) or minimum<1):
        raise ValueError("Invalid warning panel")
    index = 2*cell+flag
    size = np.bincount(index,minlength=2*(int(cell.max())+1)).reshape(-1,2)
    bad = np.bincount(index[event],minlength=size.size).reshape(-1,2)
    weight = size.min(axis=1)
    overlap = weight>=minimum
    n = len(cell)
    warning = int(flag.sum())
    tot = int(event.sum())
    right = count(flag,event)
    r = dict(count=n, warned=warning, missed=tot, identified=right,
             warning_rate=warning/n, risk=tot/n, recall=fraction(right,tot),
             risk_warned=fraction(right,warning), risk_other=fraction(tot-right,n-warning),
             ok_warned=fraction(warning-right,warning), cells=int(overlap.sum()),
             overlap=int(size[overlap].sum()), pairs=int(weight[overlap].sum()))
    if r["pairs"]:
        risk = np.average(bad[overlap]/size[overlap],axis=0,weights=weight[overlap])
        r.update(matched_warned=float(risk[1]), matched_other=float(risk[0]),
                 gap=float(risk[1]-risk[0]))
    else:
        r.update(matched_warned=None, matched_other=None, gap=None)
    return r


def refine(index, event, query, baseline):
    """One deterministic shrinkage step; never read testing outcomes."""
    size = int(max(index.max(),query.max()))+1
    n = np.bincount(index,minlength=size)[query]
    k = np.bincount(index[event],minlength=size)[query]
    return np.where(n==0,baseline,(k+WEIGHT*baseline)/(n+WEIGHT))


def flag_index(data,name):
    if name=="time_drain":
        return data["cell"]*4 + data["time"]*2 + data["drain"]
    return data["cell"]*2+data[name]


def forecast(train,test,event):
    """Baseline = prevalence, then prior level, then proposed work, then one flag."""
    x,y = train["cell"],test["cell"]
    target = train[event]
    p0 = np.full(y.shape,target.mean())
    rank = refine(x//5, target, y//5, p0)
    base = refine(x, target, y, rank)
    result = dict(mean=p0, level=rank, work=base)
    for name in FLAGS+COMBINED:
        result[name] = refine(flag_index(train,name),target,flag_index(test,name),base)
    return result


def compare(train, test, event):
    pred = forecast(train, test, event)
    y = test[event]
    brier = {k:float(np.mean((x-y)**2)) for k,x in pred.items()}
    tab = {k:contrasts(test["cell"],test[k],y) for k in FLAGS}
    return dict(observed=float(y.mean()), sample=len(y), alternatives=tab, brier=brier,
                changes={k:brier[k]-brier["time" if k=="time_drain" else "work"]
                         for k in FLAGS+COMBINED})


def signals(folder, root, tmp):
    raw, provenance = verify(folder,root,tmp)
    n,m,slots = provenance["manifest"]["dimensions"]
    path = root/"price_sale_days"/f"{m}_{folder.name}.json"
    expected = json.loads(path.read_bytes())
    prior = root/"price_sale_day_apv.json"
    if (expected["inputs"] != provenance or n!=10000 or slots!=100 or m not in (30,100)
            or folder.name not in {f"{s}_stocked-hold" for s in SEEDS}
            or json.loads(prior.read_bytes())["inputs"][path.as_posix()]!=digest(path)):
        raise ValueError("Missing original decision checks")
    e = load_checkpoint(folder/"state_450")
    config = e.config
    if (e.cycle!=FIRST-1 or config.experimental_surplus_rule!="stocked"
            or config.active_acquaintances!=slots or e.state.stock.shape!=(n,m)
            or config.seed != int(folder.name.split("_")[0])):
        raise ValueError("Different execution or state")
    ref = history(folder,FIRST,END)
    saved = read_records(folder,FIRST,END)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    sig = hashlib.sha256()
    days = deque(maxlen=LAG)
    attempts = trades = 0
    votes, costs = [], []
    for tick in range(FIRST,END+1):
        pre = {k:getattr(e.state,k).copy()
               for k in (*INITIAL,"efficiency","stock","period_time_debt")}
        weights = e.state.market.elastic_need.copy()
        p = _metrics_payload(e.step(), e)
        t = as_trades(e)
        keys = decision_hashes(e,t)
        del e._price_attempts
        if (e.cycle!=tick or (p,keys)!=ref[tick] or not check_live(e)
                or e._native_basket_execution["rayon_workers"]!=8 or len(t)!=p["accepted_trade_count"]):
            raise ValueError(f"{folder} changed at {tick}")
        attempts += p["proposed_trade_count"]
        trades += len(t)
        sig.update(json.dumps([p,keys],sort_keys=True,allow_nan=False).encode())
        check_actual(e,pre["stock"],t,saved,tick-FIRST)
        choices = evaluate(config,pre,e.state,t,weights)
        votes.append(choices)
        costs.append(shelves(config,pre,e.state.base_need,weights,t,days,choices))
        if tick%25==0:
            print(m,folder.name,tick,flush=True)
    check_state(e,folder/"state_500")
    proof = dict(decisions=sig.hexdigest(),cycles=len(votes),start=FIRST-1,trades=trades)
    arrays = {k:np.stack([v[k] for v in votes]) for k in votes[0]}
    if (proof!=expected["observed"] or proof!=raw["supplier_meta"] or attempts!=expected["attempts"]
            or analyze(votes)!=expected["decisions"] or follow(saved,arrays)!=expected["households"]):
        raise ValueError("Prior promotion or individual outcome audit changed")
    panel = event_panel(arrays,costs,saved["living"],saved["target"])
    return panel, dict(experiment=proof,attempts=attempts, source=path.as_posix(), original=digest(path),
                       observed=digest(prior), methods={k:digest(Path(__file__).with_name(k)) for k in FILES})


def score_panels(panels):
    if set(panels) != set(SEEDS):
        raise ValueError("Both paired seeds required")
    result = {}
    for test, train in (SEEDS, SEEDS[::-1]):
        result[str(test)] = {}
        for mode in ("first","all"):
            view = {s:{key:values[d["first"]] if mode=="first" else values
                       for key,values in d.items()} for s,d in panels.items()}
            if mode=="first" and any(len(np.unique(d["person"]))!=len(d["person"]) for d in view.values()):
                raise ValueError("First-event duplicates")
            result[str(test)][mode] = {k:compare(view[train],view[test],k) for k in EVENTS}
    return result


def run(runs, results, tmp):
    if priority()!=64:
        raise ValueError("Use idle priority")
    data = {}
    for m,source in ((30,"price_ten"),(100,"price_assortment")):
        panels, proof = {}, {}
        for seed in SEEDS:
            panel, check = signals(runs/source/f"{seed}_stocked-hold",results,tmp)
            panels[seed] = panel
            proof[str(seed)] = check
        data[str(m)] = dict(results=score_panels(panels),proof=proof)
    return dict(cases=data,history=LAG, horizon=HORIZON, weight=WEIGHT, rates=RATES,
                first=FIRST+LAG,last=END-HORIZON)


def flatten(data):
    for goods, panel in data["cases"].items():
        for seed, study in panel["results"].items():
            for sample, table in study.items():
                for event, row in table.items():
                    for flag, brier in row["brier"].items():
                        yield dict(goods=goods,seed=seed,sample=sample,event=event,flag=flag,
                                   size=row["sample"],brier=brier,delta=row["changes"].get(flag),
                                   **row["alternatives"].get(flag,{}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--results",type=Path,default=Path("experiment_results"))
    parser.add_argument("--tmp",type=Path,default=Path("tmp"))
    parser.add_argument("--out",type=Path,default=Path("experiment_results/price_shelf_memory"))
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        data = run(args.runs,args.results,args.tmp)
        rows = list(flatten(data))
        path = args.out.with_suffix(".csv")
        with path.open("w",encoding="utf-8",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        _atomic_write_json(args.out.with_suffix(".json"),dict(**data,table=digest(path)))
