"""Evaluate the frozen private inventory warning on later V promotions, without intervention."""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import verify_checkpoint
from scripts.price_assortment_budgets import INITIAL
from scripts.price_ladder import evaluate
from scripts.price_drawdown import physical_use, transfers, balance, booking_error
from emergent_money.consumption_metrics import actual_basket
from scripts.price_network_accounts import account
from scripts.price_relationships import advance
from scripts.price_shelf_memory import (END, EVENTS, FIRST, HORIZON, LAG, RATES, SEEDS, WEIGHT,
                                        compare, event_panel, flatten, score_panels, shelves, signals)

SPAN = END-FIRST+1
DATES = (END+SPAN//2, END+SPAN)
PRIMARY = "drain_10"
FILES = (Path(__file__).name, "price_relationships.py", "measure_price_cycles.py",
         "price_shelf_memory.py", "price_ladder.py", "price_network_accounts.py", "price_drawdown.py")


def select(panel, start, first):
    n = len(panel["day"])
    if (not n or any(v.shape != (n,) for v in panel.values())
            or panel["day"].min() < start+LAG or panel["day"].max() > start+SPAN-1-HORIZON
            or np.any(np.diff(panel["day"]) < 0)):
        raise ValueError("Invalid training or forecasting dates")
    person = panel["person"]
    mask = panel["first"]
    if (mask.dtype != bool or not np.array_equal(np.flatnonzero(mask),
                                                np.sort(np.unique(person, return_index=True)[1]))):
        raise ValueError("Incorrect first promotion")
    return {k:x[mask] if first else x for k,x in panel.items()}


def forward_score(past, later, same_seed=False):
    if (set(past) != set(SEEDS) or set(later) != set(SEEDS) or RATES[PRIMARY] != .1
            or (LAG, HORIZON, WEIGHT, FIRST, END) != (4,4,20.,451,500)):
        raise ValueError("Unexpected comparison design")
    result = {}
    for test, other in (SEEDS, SEEDS[::-1]):
        train = test if same_seed else other
        split = {}
        for mode in ("first", "all"):
            ref = select(past[train], FIRST, mode=="first")
            query = select(later[test], FIRST+SPAN, mode=="first")
            split[mode] = {k:compare(ref, query, k) for k in EVENTS}
        result[str(test)] = split
    return result


def launch(path, date, seed, m):
    engine = load_checkpoint(path)
    c = engine.config
    if (engine.cycle != date or engine.state.stock.shape != (10000, m) or c.seed != seed
            or c.active_acquaintances != 100 or c.acquaintances != 100
            or c.experimental_surplus_rule != "stocked"):
        raise ValueError("Wrong launch state")
    engine._inventory_choice_stride = 1_000_000
    engine._trace_price_attempts = True
    return engine


def physical_panel(panel, raw, targets):
    """Reuse the very same events; do not clip measured deliveries to a reported target."""
    if (raw.shape!=targets.shape or raw.ndim!=2 or len(raw)!=SPAN
            or not np.isfinite(raw).all() or not np.isfinite(targets).all()
            or np.any(targets<.9999) or np.any(raw<.9999)):
        raise ValueError("Invalid physical deliveries or targets")
    # Purchases are individual f32 subtractions in the need ledger, summed as f64 here.
    excess = raw-targets
    if np.any(excess > 1.e-6+3.e-6*targets):
        raise ValueError("Physical deliveries exceeded the rounding budget")
    stats = dict(over_absolute=int(np.sum(excess>1.e-6)), peak=float(max(0.,excess.max())),
                 relative=float(max(0.,(excess/targets).max())))
    index = panel["day"]-FIRST
    who = panel["person"]
    if (index.min()<LAG or index.max()>=SPAN-HORIZON or who.min()<0 or who.max()>=raw.shape[1]):
        raise ValueError("Invalid event for physical follow-up")
    future = index[:,None]+np.arange(1,HORIZON+1)
    actual = raw[future,who[:,None]]
    desired = targets[future,who[:,None]]
    return dict(panel, lost=np.any(actual < .99*targets[index,who,None],axis=1),
                missed=np.any(actual < .99*desired,axis=1),deep=np.any(actual < .8*desired,axis=1)), stats


def observe(folder, dest, seed, m, prior):
    """The established 30-good control is read only. For 100, save an independent resume point."""
    e = launch(folder/"state_500", END, seed, m)
    journal = dest/"observations.json"
    exists = journal.exists()
    if prior and (not exists or digest(journal)!=prior["journal"]):
        raise ValueError("Missing or altered customer journal")
    original = json.loads(journal.read_bytes())["rows"] if exists else None
    if exists and len(original)!=SPAN:
        raise ValueError("Incomplete continuation")
    sig = hashlib.sha256()
    days = deque(maxlen=LAG)
    votes, costs, logs, actual, targets = [], [], [], [], []
    states = {}
    attempts = accepted = 0
    deliveries = []
    strict = 0.
    for i in range(SPAN):
        tick = END+1+i
        pre = {k:getattr(e.state,k).copy()
               for k in (*INITIAL,"efficiency","stock","period_time_debt")}
        weights = e.state.market.elastic_need.copy()
        t, p, keys = advance(e, tick)
        row = dict(cycle=tick, metrics=p, decisions=keys)
        if exists and row != original[i]:
            raise ValueError(f"{folder} differs at {tick}")
        logs.append(row)
        attempts += p["proposed_trade_count"]
        accepted += len(t)
        sig.update(json.dumps([p,keys],sort_keys=True,allow_nan=False).encode())
        choices = evaluate(e.config,pre,e.state,t,weights)
        votes.append(choices)
        costs.append(shelves(e.config,pre,e.state.base_need,weights,t,days,choices))
        cols, _ = account(e.config,e.state,pre["stock"],t)
        actual.append(cols["living"])
        targets.append(cols["target"])
        demand, booked = actual_basket(e.state,e.backend,e.config)
        physical = physical_use(pre["stock"],pre["efficiency"],demand,e.state.base_need,t,
                                e.config.cycle_time_budget)
        f, _ = transfers(t,*physical.shape)
        f.update(consumption=physical,production=e.state.produced_this_period.astype(float),
                 spoilage=e.state.spoilage.astype(float))
        strict = max(strict,balance(pre["stock"],e.state.stock,f))
        booking_error(f,booked,demand,e.state.base_need)
        deliveries.append(physical.sum(axis=1)/e.state.base_need.sum(axis=1,dtype=float))
        if tick in DATES:
            path = dest/f"state_{tick}"
            if not exists and not path.exists():
                save_checkpoint(e,path,compressed=False)
            fields = verify_checkpoint(e,path)
            states[str(tick)] = dict(fields=fields, hashes={
                ext:digest(path/f"checkpoint_latest.{ext}") for ext in ("json","npz")})
            print(m, seed, tick, "matched" if exists else "saved",flush=True)
    metrics = dict(start=END,cycles=SPAN,trades=accepted,decisions=sig.hexdigest())
    if prior:
        if (metrics != prior["metrics"] or attempts != prior["attempts"]
                or states != prior["states"] or prior["restart"] != dict(start=DATES[0],end=DATES[1])):
            raise ValueError("Earlier 30-good follow-up changed")
    else:
        second = launch(dest/f"state_{DATES[0]}",DATES[0],seed,m)
        for row in logs[SPAN//2:]:
            _, p, keys = advance(second,row["cycle"])
            if (p,keys) != (row["metrics"],row["decisions"]):
                raise ValueError("Checkpoint continuation changed an actual event")
        verify_checkpoint(second,dest/f"state_{DATES[1]}")
        if not exists:
            _atomic_write_json(journal,dict(rows=logs))
    report = dict(metrics=metrics,attempts=attempts,states=states,journal=digest(journal),
                  restart="prior" if prior else "checked",folder=dest.as_posix())
    arrays = {k:np.stack([v[k] for v in votes]) for k in votes[0]}
    panel = event_panel(arrays,costs,np.stack(actual),np.stack(targets))
    delivered,report["rounding"] = physical_panel(panel,np.stack(deliveries),np.stack(targets))
    panel["day"] = panel["day"] + SPAN
    delivered["day"] = delivered["day"] + SPAN
    report["balance_bound"] = strict
    report["class_changes"] = class_changes(panel,delivered)
    return panel, delivered, report


def class_changes(booked, physical):
    for k in booked:
        if k not in EVENTS and not np.array_equal(booked[k],physical[k]):
            raise ValueError(f"Different forecast inputs for {k}")
    return {k:dict(first=int(((booked[k]!=physical[k])&booked["first"]).sum()),
                   all=int((booked[k]!=physical[k]).sum())) for k in EVENTS}


def run(runs, results, tmp):
    if priority()!=64:
        raise ValueError("Use idle priority")
    memory = results/"price_shelf_memory.json"
    previous = json.loads(memory.read_bytes())
    if (previous["rates"] != RATES or previous["weight"] != WEIGHT
            or previous["first"] != FIRST+LAG or previous["last"] != END-HORIZON
            or digest(memory.with_suffix(".csv")) != previous["table"]):
        raise ValueError("Training protocol changed")
    control = results/"price_relationships.json"
    chains = json.loads(control.read_bytes())["cases"]
    data = {}
    for m,source in ((30,"price_ten"), (100,"price_assortment")):
        past, now, proofs, checks, physical = {}, {}, {}, {}, {}
        folders = {s:runs/source/f"{s}_stocked-hold" for s in SEEDS}
        for seed, folder in folders.items():
            past[seed], proofs[str(seed)] = signals(folder,results,tmp)
        if dict(results=score_panels(past),proof=proofs) != previous["cases"][str(m)]:
            raise ValueError("Published early results did not reproduce")
        for seed,folder in folders.items():
            if m==30:
                prior = chains[folder.name]["later"]
                dest = runs/"price_relationships"/folder.name
            else:
                prior = None
                dest = runs/"price_shelf_future"/folder.name
            now[seed],physical[seed],checks[str(seed)] = observe(folder,dest,seed,m,prior)
        data[str(m)] = dict(results=forward_score(past, now), same=forward_score(past, now, True),
                            proof=proofs, followup=checks, delivered=forward_score(past,physical))
    return dict(cases=data,history=LAG, horizon=HORIZON, weight=WEIGHT, rates=RATES,
                primary=PRIMARY, first=END+1+LAG,last=END+SPAN-HORIZON,
                methods={k:digest(Path(__file__).with_name(k)) for k in FILES},
                training=digest(memory), controls=digest(control))


def table(data):
    for name in ("results", "same"):
        view = {m:dict(results=c[name]) for m,c in data["cases"].items()}
        for row in flatten(dict(cases=view)):
            yield dict(training="other" if name=="results" else "same", **row)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--results",type=Path,default=Path("experiment_results"))
    parser.add_argument("--tmp",type=Path,default=Path("tmp"))
    parser.add_argument("--out",type=Path,default=Path("experiment_results/price_shelf_future"))
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        data = run(args.runs,args.results,args.tmp)
        rows = list(table(data))
        path = args.out.with_suffix(".csv")
        with path.open("w",encoding="utf-8",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        _atomic_write_json(args.out.with_suffix(".json"),dict(**data,table=digest(path)))
