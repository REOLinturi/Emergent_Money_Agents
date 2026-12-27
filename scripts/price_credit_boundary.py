"""Paired replay of accepted transactions near a rounded gain of one."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path, array_fields
from emergent_money.long_run import _metrics_payload, load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_basket_production import clone
from scripts.price_observation_audit import credits, F, EPS
from scripts.price_policy_panel import TRIALS, ROOT, ADDITIONAL, SEEDS
from scripts.mature_capture import as_trades


def details(t, old, s, index):
    row = t[index]
    a,b,x,y = (int(row[k]) for k in ("actor", "peer", "x", "y"))
    bid, ask = old
    buy_a = min(bid[a,x],ask[a,x]) if row["inventory"] else bid[a,x]
    sell_a = ask[a,y]
    buy_b = s.purchase_price[b,y] if a>b else bid[b,y]
    sell_b = s.sales_price[b,x] if a>b else ask[b,x]
    tx, rate = row["x_net"]/row["x_gross"], row["y_net"]/row["x_net"]
    price = row["y_gross"]/row["x_net"]
    a32 = buy_a/max(EPS,sell_a*F(price))
    b32 = buy_b*F(rate)/max(EPS,sell_b/max(F(tx),EPS))
    if min(a32,b32)>1:
        raise ValueError("No rounded gain")
    return dict(order=int(index), actor=a, peer=b, x=x, y=y, inventory=bool(row["inventory"]),
                gain32=[float(a32),float(b32)], gain64=[float(buy_a/(float(sell_a)*price)),
                    float(float(buy_b)*rate*tx/sell_b)], prices=[float(q) for q in (buy_a,sell_a,buy_b,sell_b)],
                quantities=[float(row[k]) for k in ("x_net","x_gross","y_net","y_gross")])


def first_difference(x,y):
    mask = (x.sales_price!=y.sales_price) | (x.purchase_price!=y.purchase_price)
    if not mask.any():
        return None
    i,j = np.argwhere(mask)[0]
    return dict(agent=int(i),good=int(j),role=int(x.role[i,j]),differences=int(mask.sum()),
                before=[float(x.purchase_price[i,j]),float(x.sales_price[i,j])],
                corrected=[float(y.purchase_price[i,j]),float(y.sales_price[i,j])])


def replay(folder, start, expected):
    a = load_checkpoint(folder/f"state_{start}")
    if a.config.experimental_complete_price_observations:
        raise ValueError("The archived reference should use original price accounting")
    b = clone(a)
    b.config = replace(a.config,experimental_complete_price_observations=True)
    for engine in (a,b):
        engine._inventory_choice_stride = 1_000_000
    source = (folder/"metrics.jsonl").read_bytes().splitlines()
    result = dict(path=str(folder), start=start, journal=digest(folder/"metrics.jsonl"),
                  events=[], first_quote=None, first_trade=None, periods=[])
    n = 0
    while n<10 or n<max((ev["cycle"]-start+4 for ev in result["events"]), default=0):
        n += 1
        before = (a.state.purchase_price.copy(), a.state.sales_price.copy())
        metrics = _metrics_payload(a.step(),a)
        b.step()
        if a.cycle<=len(source) and metrics!=json.loads(source[a.cycle-1]):
            raise ValueError(f"Different control {a.cycle}")
        t,u = as_trades(a),as_trades(b)
        if n<=10:
            _,_,ok,_,_ = credits(t,before,(a.state.purchase_price,a.state.sales_price))
            for idx in np.flatnonzero(~ok):
                result["events"].append(dict(cycle=a.cycle,**details(t,before,a.state,idx)))
        same = np.array_equal(t,u)
        if not same and result["first_trade"] is None:
            prefix = min(len(t),len(u))
            where = np.flatnonzero(t[:prefix]!=u[:prefix])
            i = int(where[0]) if len(where) else prefix
            result["first_trade"] = dict(cycle=a.cycle,prefix=i)
        diff = first_difference(a.state,b.state)
        if diff and result["first_quote"] is None:
            result["first_quote"] = dict(cycle=a.cycle,**diff)
        mismatches = {}
        for (k,v),(h,w) in zip(array_fields(a.state),array_fields(b.state),strict=True):
            if k!=h:
                raise ValueError("Different state fields")
            if not np.array_equal(v,w):
                mismatches[k] = int(np.count_nonzero(v!=w))
        result["periods"].append(dict(cycle=a.cycle,same_trades=same,mismatches=mismatches))
    if expected!=len(result["events"]):
        raise ValueError("Wrong number of uncredited trades")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--panels",type=Path,nargs="+",required=True)
    args = p.parse_args()
    _worker_setup(8)
    report = dict(binary=digest(native_binary_path()), cases=[], panels={})
    with AwakeGuard():
        for path in args.panels:
            panel = json.loads(path.read_bytes())
            report["panels"][path.name] = digest(path)
            for name,data in panel["trials"].items():
                folder = (ROOT if int(name.split("_")[0]) in SEEDS else ADDITIONAL)/name
                if digest(folder/"metrics.jsonl")!=data["source"]:
                    raise ValueError(f"Changed source {folder}")
                for start,sample in data["samples"].items():
                    if not sample.get("uncredited"):
                        continue
                    case = replay(folder,int(start),sample["uncredited"])
                    report["cases"].append(case)
                    print(name,start,case["events"],case["first_quote"],case["first_trade"],flush=True)
    _atomic_write_json(args.out,report)
