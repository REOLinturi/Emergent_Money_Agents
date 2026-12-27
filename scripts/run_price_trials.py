"""Serial controlled basket runs. Results and restart points are isolated by arm/seed."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.config import BUDGET_RULES
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import (load_checkpoint, save_checkpoint, _metrics_payload,
                                      _atomic_write_json)
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades
from scripts.run_inventory_pairs import research_config, SEEDS
from scripts.run_stock_comparison import stock_config

ROOT = Path("runs/personal_price_trials")
ARMS = {
    "control": {},
    "personal": dict(experimental_personal_prices=True),
    "window": dict(experimental_personal_prices=True, experimental_retail_price_window=4),
    "floor": dict(experimental_personal_prices=True, experimental_retail_replacement_floor=True),
    "both": dict(experimental_personal_prices=True, experimental_retail_price_window=4,
                 experimental_retail_replacement_floor=True),
    "continuous": dict(experimental_personal_prices=True, experimental_retail_price_window=4,
                       experimental_retail_replacement_floor=True, experimental_retail_floor_in_scarcity=True),
    "step": dict(experimental_personal_prices=True, experimental_retail_step=True),
    "ledger": dict(experimental_personal_prices=True, experimental_retail_price_window=4,
                   experimental_price_gross_outflow=True),
    "single": dict(experimental_personal_prices=True, experimental_retail_price_window=4,
                   experimental_liquidity_single_inflow=True),
    "delivery": dict(experimental_personal_prices=True, experimental_retail_price_window=4,
                     experimental_price_gross_outflow=True, experimental_producer_deliveries=True),
    "simple": dict(experimental_personal_prices=True, experimental_retail_price_window=4,
                   experimental_price_gross_outflow=True, experimental_producer_deliveries=True,
                   experimental_liquidity_single_inflow=True),
    "retail": dict(experimental_personal_prices=True, experimental_retail_price_window=4,
                   experimental_price_gross_outflow=True, experimental_producer_deliveries=True,
                   experimental_complete_price_observations=True),
}
for _rule in ("clamp","passive","bounded","uses"):
    ARMS[_rule] = dict(ARMS["retail"],experimental_surplus_rule=_rule)
ARMS["hold"] = dict(ARMS["retail"],experimental_retail_hold_bid=True)
for _rule in ("residual","baseline"):
    ARMS[_rule] = dict(ARMS["retail"],experimental_consumption_rule=_rule)
for _rule in BUDGET_RULES:
    ARMS[_rule] = dict(ARMS["baseline"],experimental_surplus_rule=_rule)
for _rule in ("baseline", *BUDGET_RULES):
    ARMS[_rule+"-hold"] = dict(ARMS[_rule],experimental_retail_hold_bid=True)


def configuration(seed, arm):
    return replace(research_config(seed), **ARMS[arm])


def diagnostics(before, t, s, exceptions=None):
    a, b, x, y = (t[k] for k in ("actor", "peer", "x", "y"))
    late = a > b
    bid, ask = before
    receiver = np.where(late,s.purchase_price[b,y],bid[b,y])
    other = np.where(late,s.sales_price[b,x],ask[b,x])
    mine = np.where(t["inventory"],np.minimum(bid[a,x],ask[a,x]),bid[a,x])
    surplus = mine*t["x_net"]-ask[a,y]*t["y_gross"]
    peer = receiver*t["y_net"]-other*t["x_gross"]
    if not (np.isfinite(surplus).all() and np.isfinite(peer).all()):
        raise ValueError("Nonfinite private surplus")
    if exceptions is not None:
        for i in np.flatnonzero((surplus<0) | (peer<0)):
            u,v = t["x_net"][i],t["y_net"][i]
            tx,ty = u/t["x_gross"][i], v/t["y_gross"][i]
            left = receiver[i]/other[i]*np.float32(tx)
            right = ask[a[i],y[i]]/(mine[i]*np.float32(ty))
            lost = max(-surplus[i],-peer[i])
            friction = (other[i]*(t["x_gross"][i]-u) +
                        ask[a[i],y[i]]*(t["y_gross"][i]-v))
            exceptions.append(dict(index=int(i),actor=int(a[i]),peer=int(b[i]),
                x=int(x[i]),y=int(y[i]),inventory=bool(t["inventory"][i]),
                bid_x=float(mine[i]),ask_y=float(ask[a[i],y[i]]),
                bid_y=float(receiver[i]),ask_x=float(other[i]),
                tx=float(tx),ty=float(ty),rate=float(v/u),x_net=float(u),y_net=float(v),
                gain_a=float(surplus[i]),gain_b=float(peer[i]),score32=float(left-right),
                score64=float(float(receiver[i])/other[i].item()*tx-
                              float(ask[a[i],y[i]])/(mine[i].item()*ty)),
                loss_fraction=float(max(-surplus[i]/(mine[i]*u),-peer[i]/(receiver[i]*v))),
                loss_per_friction=float(lost/friction) if friction>0 else None))
    retail = s.role==11
    if (not np.isfinite(s.stock).all() or s.stock.min()<0 or not np.isfinite(s.sales_price).all()
        or not np.isfinite(s.purchase_price).all() or s.sales_price.min()<=0
        or s.purchase_price.min()<=0 or (s.purchase_price[retail]>=s.sales_price[retail]).any()):
        invalid = (~np.isfinite(s.purchase_price) | ~np.isfinite(s.sales_price) | ~np.isfinite(s.stock)
                   | (s.purchase_price<=0) | (s.sales_price<=0) | (s.stock<0)
                   | (retail & (s.purchase_price>=s.sales_price)))
        i,g = np.argwhere(invalid)[0]
        raise ValueError(f"Invalid stock or reservation price for agent {i}, good {g}: "
                         f"stock={s.stock[i,g]}, bid={s.purchase_price[i,g]}, ask={s.sales_price[i,g]}")
    pay = ~t["inventory"]
    rare = y<8
    paid = ask[a,y]*t["y_gross"]
    jump = s.sales_price>=ask*1.2
    # Distinct needs covered and distinct agents paying with the same good.
    positions = a*s.stock.shape[1]+y
    variety = np.zeros(s.stock.shape,np.uint32)
    np.bitwise_or.at(variety,(a[pay],y[pay]),np.left_shift(np.uint32(1),x[pay].astype(np.uint32)))
    diverse = np.bitwise_count(variety)>=2
    return dict(trades=len(t), consume=int(pay.sum()), rare_consume=int((pay&rare).sum()),
        rare_value=float(paid[pay&rare].sum()), consumption_value=float(paid[pay].sum()),
        diverse=int(diverse.sum()), diverse_rare=int(diverse[:,:8].sum()),
        used=int(np.unique(positions[pay]).size), used_rare=int(np.unique(positions[pay&rare]).size),
        loss=int(((surplus<-.01)|(peer<-.01)).sum()),
        loss_max=max(0.,-float(surplus.min(initial=0)),-float(peer.min(initial=0))),
        negative=int(((surplus<0)|(peer<0)).sum()),
        merchants=int(retail.sum()), rare_merchants=int(retail[:,:8].sum()),
        jumps=int((jump&retail).sum()), rare_jumps=int((jump&retail)[:,:8].sum()),
        p99=float(np.quantile(s.sales_price[retail],.99)) if retail.any() else None,
        max_ask=float(s.sales_price.max()), min_ask=float(s.sales_price.min()))


def journal_rows(path, target):
    raw = path.read_bytes() if path.exists() else b""
    if raw and not raw.endswith(b"\n"):
        raise ValueError(f"Incomplete last record: {path}")
    rows = [json.loads(row) for row in raw.splitlines()]
    if len(rows)>target or any(row["cycle"]!=n for n,row in enumerate(rows,1)):
        raise ValueError(f"Incorrect cycle sequence: {path}")
    return rows


def check_record(rows, actual):
    n = actual["cycle"]
    if n > len(rows):
        return False
    expected = rows[n-1]
    if expected.keys()!=actual.keys() or any(expected[k]!=v for k,v in actual.items() if k!="seconds"):
        raise ValueError(f"Journal replay disagrees at cycle {n}")
    return True


def decision_hashes(engine, trades):
    """Split each digest into exact integer columns for the numeric journal."""
    out = {}
    attempts = engine._price_attempts
    if attempts.size != 13 * engine._proposed_trade_count:
        raise ValueError("Incomplete decision trace")
    for key, arrays in (("attempts", (attempts,)), ("settlements", (trades,)),
                        ("published", (engine.state.purchase_price, engine.state.sales_price))):
        digest16 = hashlib.blake2b(digest_size=16)
        for array in arrays:
            digest16.update(np.ascontiguousarray(array))
        out.update({f"{key}_{i}": value for i,value in enumerate(struct.unpack("<4I",digest16.digest()))})
    return out


def run(root, arm, seed, target, recover=False, verify_turns=False, outcomes=False):
    cfg = configuration(seed,arm)
    folder = root/f"{seed}_{arm}"
    manifest = dict(config=asdict(cfg),binary=digest(native_binary_path()))
    if verify_turns:
        manifest.update(decisions="blake2b-128",live_requested=os.environ.get("EM_PRICE_LIVE"))
    if outcomes:
        if target != 500:
            raise ValueError("Household panels use the fixed 500-cycle checkpoint schedule")
        manifest["household_panel"] = 1
    path = folder/"trial.json"
    if path.exists():
        saved = json.loads(path.read_bytes())
        saved["config"] = stock_config(saved["config"])
        if saved != manifest:
            raise ValueError("Refusing to mix native binaries or configurations")
        if recover and not (folder/"checkpoint_latest.json").exists():
            e = SimulationEngine.create(cfg)
        else:
            e = load_checkpoint(folder)
        if e.config != cfg:
            raise ValueError("Wrong saved policy")
    else:
        folder.mkdir(parents=True,exist_ok=False)
        _atomic_write_json(path,manifest)
        e = SimulationEngine.create(cfg)
    collector = None
    if outcomes:
        from scripts.price_household_panel import Collector
        collector = Collector(folder,e.cycle)
    # Log trades on the real path only, without collecting unnecessary finalists.
    e._inventory_choice_stride = 1_000_000
    if verify_turns:
        e._trace_price_attempts = True
    history = [journal_rows(folder/name,target) for name in ("metrics.jsonl","prices.jsonl")]
    counts = [len(rows) for rows in history]
    if min(counts)<e.cycle or counts[0]-counts[1] not in (0,1) or (not recover and max(counts)!=e.cycle):
        raise ValueError("Inconsistent journal; verify before continuing")
    if max(counts)>e.cycle:
        print("Checking uncheckpointed journal",folder,e.cycle,max(counts),flush=True)
    with (folder/"metrics.jsonl").open("a",encoding="utf-8") as metrics, (
            folder/"prices.jsonl").open("a",encoding="utf-8") as stats:
        for n in range(e.cycle+1,target+1):
            before = e.state.purchase_price.copy(),e.state.sales_price.copy()
            start = perf_counter()
            step = e.step()
            elapsed = perf_counter()-start
            m = _metrics_payload(step,e)
            t = as_trades(e)
            if (e._native_basket_execution["selected"]!="optimized" or len(t)!=m["accepted_trade_count"]
                    or e._native_basket_execution["rayon_workers"]!=8):
                raise ValueError("Wrong engine or incomplete trace")
            exceptions = []
            record = dict(cycle=n,seconds=elapsed,**diagnostics(before,t,e.state,exceptions))
            if verify_turns:
                from scripts.benchmark_price_search import check_live
                record.update(decision_hashes(e,t), live=int(check_live(e)))
                del e._price_attempts
            seen = [check_record(history[0],m),check_record(history[1],record)]
            if exceptions:
                _atomic_write_json(folder/f"border_{n}.json",dict(cycle=n,exceptions=exceptions))
            for f, data, existing in ((metrics,m,seen[0]),(stats,record,seen[1])):
                if existing:
                    continue
                f.write(json.dumps(data,allow_nan=False)+"\n")
                f.flush()
            if collector is not None:
                collector.append(e)
            if n%25==0 or n==target or n in (40,490):
                if collector is not None:
                    collector.publish(n)
                save_checkpoint(e,folder,compressed=False)
                if n in (40,150,300,490):
                    save_checkpoint(e,folder/f"state_{n}",compressed=False)
                print(seed,arm,n,round(elapsed,3),round(m["living_standard_mean"],2),
                      round(m["living_standard_median"],2),round(m["rare_goods_exchange_media_share"],3),
                      record["loss"],flush=True)
    if collector is not None:
        manifest["outcomes"] = collector.hashes
    _atomic_write_json(folder/"verified.json",dict(**manifest,cycles=e.cycle,
        metrics_sha256=digest(folder/"metrics.jsonl"),prices_sha256=digest(folder/"prices.jsonl")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--target",type=int,default=500)
    p.add_argument("--outcomes",action="store_true",help="Save separate private household panels (500 cycles)")
    p.add_argument("--verify-turns",action="store_true",help="Record ordered attempt, trade and price digests")
    p.add_argument("--recover",action="store_true",help="Recompute and verify any journal tail after an interrupted run.")
    args=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        for arm in args.arms:
            for seed in args.seeds:
                run(args.root,arm,seed,args.target,args.recover,args.verify_turns,args.outcomes)
