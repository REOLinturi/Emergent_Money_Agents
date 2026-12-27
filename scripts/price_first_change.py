"""Identify the first different price decision before trajectories can diverge."""
import argparse
from pathlib import Path
import json

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades
from scripts.replay_personal_prices import flows
from scripts.run_price_trials import configuration, SEEDS
from scripts.audit_price_search import FIELDS


def decision(seed, first, second, limit):
    left,right = [SimulationEngine.create(configuration(seed,arm)) for arm in (first,second)]
    for e in (left,right):
        e._inventory_choice_stride = 1_000_000
    prior = None
    for cycle in range(1,limit+1):
        a,b = left.state, right.state
        ask,bid = a.sales_price.copy(),a.purchase_price.copy()
        carry_count = a.sales_times.copy()
        elastic = a.market.elastic_need.copy()
        left.step()
        right.step()
        t,u = as_trades(left),as_trades(right)
        current,after,_ = flows(t,a,gross_outflow=left.config.experimental_price_gross_outflow)
        different = (a.sales_price!=b.sales_price)|(a.purchase_price!=b.purchase_price)
        if different.any():
            i = int(np.flatnonzero(different.any(axis=1))[0])
            g = int(np.flatnonzero(different[i])[0])
            prefix = t[t["actor"]<=i]
            np.testing.assert_array_equal(prefix,u[u["actor"]<=i])
            for key in ("efficiency","role","stock_limit","needs_level"):
                np.testing.assert_array_equal(getattr(a,key)[:i+1],getattr(b,key)[:i+1],err_msg=key)
            other, tail, _ = flows(u,b,gross_outflow=right.config.experimental_price_gross_outflow)
            def at_decision(state,late):
                return (state.stock[i]+state.spoilage[i]+late["sold"][i]-late["bought"][i])
            np.testing.assert_allclose(at_decision(a,after),at_decision(b,tail),rtol=1.e-10,atol=1.e-8)
            m = (i,g)
            def view(s):
                return dict(bid=float(s.purchase_price[m]),ask=float(s.sales_price[m]))
            def amounts(k):
                return dict(early=float(current[k][m]),carry=float(prior[k][m]) if prior else 0.)
            return dict(cycle=cycle,identical_trades_through_turn=len(prefix),
                        changed_in_turn=int(different[i].sum()),
                        agent=i,good=g,role=int(a.role[m]),efficiency=float(a.efficiency[m]),
                        starting_ask=float(ask[m]),starting_bid=float(bid[m]),
                        carry_count=int(carry_count[m]),sold=amounts("sold"),bought=amounts("bought"),
                        alternate_early_sold=float(other["sold"][m]),
                        delivered=amounts("delivered") if "delivered" in current else None,
                        sales=amounts("count"),
                        need=float(a.base_need[m]+elastic[g]*max(0.,a.needs_level[i]-1.)),
                        stock=float(a.stock[m]+a.spoilage[m]+after["sold"][m]-after["bought"][m]),
                        quotes={first:view(a),second:view(b)})
        np.testing.assert_array_equal(t,u)
        prior = after
    raise AssertionError("No price difference in given window")


def first_quantity(seed, first, second, limit):
    a,b = (SimulationEngine.create(configuration(seed,arm)) for arm in (first,second))
    for engine in (a,b):
        engine._inventory_choice_stride = 1_000_000
        engine._trace_price_attempts = True
    result = {}
    for cycle in range(1,limit+1):
        a.step()
        b.step()
        left, right = (e._price_attempts.reshape(-1,len(FIELDS)) for e in (a,b))
        length = min(len(left),len(right))
        if "first_target" not in result:
            hit = np.flatnonzero((left[:length]!=right[:length]).any(axis=1))
            if len(hit):
                i = int(hit[0])
                stop = FIELDS.index("maximum")
                if (left[i,1]!=1 or not np.array_equal(left[i,:6],right[i,:6])
                        or left[i,stop]==right[i,stop] or left[i,7]!=right[i,7]):
                    raise ValueError(f"Different ranking before target: {left[i]} vs {right[i]}")
                result["first_target"] = dict(cycle=cycle, prior_attempts=i,
                    **{k:dict(zip(FIELDS,t[i].tolist())) for k,t in ((first,left),(second,right))})
            elif len(left) != len(right):
                raise ValueError("Unmatched attempt sequence before target")
        x,y = as_trades(a),as_trades(b)
        m = min(len(x),len(y))
        changed = np.flatnonzero(x[:m] != y[:m])
        if len(changed) or len(x) != len(y):
            i = int(changed[0]) if len(changed) else m
            def at(t):
                return {k:t[k][i].item() for k in t.dtype.names} if i<len(t) else None
            result["first_trade"] = dict(cycle=cycle, prior_trades=i, **{first:at(x),second:at(y)})
            return result
    raise AssertionError("No different trade in given window")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("experiment_results/price_first_change.json"))
    p.add_argument("--limit",type=int,default=50)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ledger",action="store_true")
    group.add_argument("--continuous",action="store_true")
    group.add_argument("--delivery",action="store_true")
    group.add_argument("--single",action="store_true")
    args=p.parse_args()
    _worker_setup(8)
    out = dict(binary=digest(native_binary_path()),decisions=[])
    with AwakeGuard():
        for seed in SEEDS:
            pairs = (("window","ledger"),) if args.ledger else (
                ("control","personal"),("personal","window"),("personal","floor"))
            if args.continuous:
                pairs = (("both","continuous"),)
            if args.delivery:
                pairs = (("ledger","delivery"),)
            if args.single:
                out["decisions"].append(dict(seed=seed, **first_quantity(seed,"window","single",args.limit)))
                continue
            for a,b in pairs:
                row = decision(seed,a,b,args.limit)
                print(seed,a,b,row["cycle"],row["agent"],flush=True)
                out["decisions"].append(dict(seed=seed,**row))
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
