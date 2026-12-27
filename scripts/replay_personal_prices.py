"""Observe personal intervals, price increases and next three periods on exact replays."""
import argparse
from collections import Counter, deque
from pathlib import Path
import json

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades, check_state
from scripts.payment_access import step
from scripts.run_price_trials import configuration, ROOT, ARMS, SEEDS
from scripts.standardization_payments import totals
from scripts.transparency_trial import observe, history

STARTS = (40, 150, 300, 490)
SLICES = {"all": slice(None), "rare": slice(8), "other": slice(8, None)}


def flows(t, state, *, gross_outflow=False):
    a,b,x,y = (t[k] for k in ("actor", "peer", "x", "y"))
    late = a > b
    if np.any(a == b) or np.any(a[1:] < a[:-1]):
        raise ValueError("This audit needs serial actor turns")
    dims = state.stock.shape
    def add(i,j,v):
        z = np.zeros(dims)
        np.add.at(z,(i,j),v)
        return z
    passive = lambda mask, v: add(b[mask],y[mask],v[mask])
    sales = lambda mask: add(b[mask],x[mask],t["x_gross"][mask])
    late_in = passive(late, t["y_net"])
    late_out = sales(late)
    incoming = passive(~late,t["y_net"])
    early = dict(sold=sales(~late)+add(a,y,t["y_gross" if gross_outflow else "y_net"]),
                 bought=incoming+add(a,x,t["x_net"]),
                 stocked=incoming+add(a,x,t["x_net"]*t["inventory"]),
                 count=add(b[~late],x[~late],1)+add(a,y,1))
    after = dict(sold=late_out, bought=late_in, stocked=late_in,
                 count=add(b[late],x[late],1))
    if gross_outflow:
        early["delivered"] = add(b[~late],x[~late],t["x_net"][~late])+add(a,y,t["y_net"])
        after["delivered"] = add(b[late],x[late],t["x_net"][late])
    late_cost = passive(late,t["x_gross"]*state.sales_price[b,x])
    return early,after,late_cost


def pricing(cfg, s, ask, prior_elastic, prior_late, now, after, late_cost, prior_role):
    # Reconstruct the end of the actor turn, not the end of the calendar cycle.
    sold = now["sold"]+prior_late["sold"]
    producer_sales = now["sold"]
    if cfg.experimental_producer_deliveries:
        delivered = now["delivered"]+prior_late["delivered"]
        sold = np.where(s.role==12, delivered, sold)
        producer_sales = now["delivered"]
        np.testing.assert_allclose(s.price_observations[...,2*cfg.experimental_retail_price_window],
                                   after["delivered"],rtol=1.e-12)
    bought = now["bought"]+prior_late["bought"]
    count = now["count"]+prior_late["count"]
    stock = s.stock+s.spoilage+after["sold"]-after["bought"]
    need = s.base_need+(s.needs_level[:,None]-1).clip(min=0)*prior_elastic
    retailer = s.role==11
    cost = 1./s.efficiency.astype(float)
    capacity = np.maximum(need.astype(float)*cfg.history,s.stock_limit)/(1-float(np.float32(cfg.spoilage_rate)))**cfg.history
    factor = np.minimum(1.,capacity/np.maximum(stock,1e-6))
    original = cost*factor/cfg.price_reduction
    continuous = original
    if cfg.experimental_retail_replacement_floor:
        landed = s.price_observations[..., -2:]
        value = (landed[...,0]-late_cost)/cfg.activity_discount
        volume = (landed[...,1]-after["bought"])/cfg.activity_discount
        recent = (s.recent_sales.astype(float)-after["sold"])/cfg.activity_discount
        cover = np.clip(volume / np.maximum(np.maximum(need,recent),cfg.min_trade_quantity),0,1)
        cheaper = np.minimum(cost,np.divide(value,volume,out=cost.copy(),where=volume>1e-7))
        replenishment = cost*(1.-cover)+cheaper*cover
        continuous = replenishment*factor/cfg.price_reduction
        cost = np.where(retailer & ((stock>need) | cfg.experimental_retail_floor_in_scarcity),
                        replenishment,cost)
    floor = cost*factor/cfg.price_reduction
    base = np.maximum(ask,floor)
    increased = retailer & (s.sales_price>ask*1.00001)
    learned = increased & (s.sales_price>base*1.00001)
    floor_only = increased & ~learned
    jump = retailer & (s.sales_price>=ask*1.2)
    floor_jump = jump & (floor>=ask*1.19999)
    shortage_jump = floor_jump & (stock<=need+1.e-6)
    through = (sold>0) & (sold+cfg.min_trade_quantity>=bought)
    partial = (now["sold"]>0) & (now["sold"]+cfg.min_trade_quantity>=now["bought"])
    gate = through if cfg.experimental_personal_prices else partial
    eligible = retailer & (count>1) & (stock <= need+1e-6)
    if np.any(learned & ~(eligible & gate)):
        raise ValueError("Unexpected learned price increase")
    if np.any(retailer & (s.sales_price < floor*.99998)):
        raise ValueError("Sale below inferred retailer floor")
    if cfg.experimental_personal_prices:
        np.testing.assert_allclose(s.price_observations[...,0],after["sold"],rtol=1e-12)
        np.testing.assert_allclose(s.price_observations[...,1],after["bought"],rtol=1e-12)
    producer = (s.role==12) & (stock>need)
    low = producer_sales < need
    missed = low & (sold>=need)
    return dict(retail=retailer, up=increased, floor_only=floor_only,
                jump=jump, floor_jump=floor_jump, shortage_jump=shortage_jump,
                jump_entry=jump & (prior_role!=11),
                gate_jump=shortage_jump & (continuous<ask*1.19999),
                gate_jump_stayed=shortage_jump & (continuous<ask*1.19999) & (prior_role==11),
                cheaper=retailer & (floor<original*.99999),
                floor_binding=retailer & np.isclose(s.sales_price, floor, rtol=2e-5,atol=0.),
                learned=learned, steep=learned & (s.sales_price>=base*1.19999),
                capped=learned & (s.sales_price>=base*1.29999),
                inconsistent=learned & ~through, mismatch=eligible & (through!=partial),
                scarcity=eligible & through, surplus=retailer & (stock>need+1.e-6),
                shifted=retailer & (s.sales_price<original*.99999),
                markdown=retailer & (s.sales_price<ask*.99999),
                producer=producer, producer_low=producer & low,
                producer_missed=producer & missed,
                producer_missed_cut=producer & missed & (s.sales_price<ask*.99999),
                producer_actual_low=producer & (sold<need),
                retail_missed=retailer & (stock>need) & missed,
                sold=sold>0., stocked=now["stocked"]+prior_late["stocked"]>0.)


def next_three(points):
    out = {k:Counter() for k in SLICES}
    for i, current in enumerate(points[:-3]):
        future = points[i+1:i+4]
        later = {k: np.logical_or.reduce([f[k] for f in future]) for k in ("sold","stocked","markdown")}
        for label, region in SLICES.items():
            counts = out[label]
            def n(mask):
                return int(mask[:,region].sum())
            counts.update({k:n(v) for k,v in current.items() if k not in ("sold","stocked")})
            if "jump" in current and i>0:
                counts["jump_after_shift"] += n(current["jump"] & points[i-1]["shifted"])
                counts["jump_observed_prior"] += n(current["jump"])
            for group in ("scarcity","learned","floor_only","surplus","shifted"):
                eligible = current[group]
                counts.update({group+"_"+k:n(eligible & v) for k,v in later.items()})
                counts[group+"_both"] += n(eligible & later["sold"] & later["stocked"])
                counts[group+"_idle"] += n(eligible & ~later["sold"] & ~later["stocked"])
    return out


def order_diagnostic(points):
    # Condition on price decisions, not on all agents or final calendar positions.
    result = {}
    for band, ids in enumerate(np.array_split(np.arange(len(points[0]["retail"])),5)):
        sums = Counter()
        for sample in points:
            for key in ("producer","producer_missed","producer_missed_cut","producer_actual_low",
                        "surplus","retail_missed","retail","mismatch","inconsistent"):
                sums[key] += int(sample[key][ids].sum())
        result[str(band+1)] = sums
    return result


def specialization(state, efficiency_before):
    # Learning updates efficiency at turn end. Use the actual pre-learning rates.
    amount = state.produced_this_period.astype(float)
    work = amount / efficiency_before
    work_total = work.sum(axis=1)
    focus = np.divide(work.max(axis=1),work_total,out=np.zeros_like(work_total),where=work_total>0)
    volume = amount.sum(axis=0)
    shares = np.divide(amount, volume, out=np.zeros_like(amount),where=volume>0)
    hhi = (shares**2).sum(axis=0)
    return dict(mean_focus=float(focus.mean()), median_focus=float(np.median(focus)),
                over_90=float((focus>=.90).mean()), over_50=float((focus>=.50).mean()),
                work=float(work_total.sum()), units_per_time=float(amount.sum()/work_total.sum()),
                mean_producer_hhi=float(hhi.mean()), rare_producer_hhi=float(hhi[:8].mean()),
                rare_top1=float(shares[:,:8].max(axis=0).mean()))


def replay(folder, cfg, start):
    rows = (folder/"metrics.jsonl").read_bytes().splitlines()
    e = load_checkpoint(folder/f"state_{start}")
    if e.config!=cfg or e.cycle!=start:
        raise ValueError("Policy or checkpoint mismatch")
    e._inventory_choice_stride = 1_000_000
    past = deque(maxlen=5)
    points, prior_late = [],None
    payments = {r:Counter() for r in SLICES}
    production = Counter()
    trades = 0
    for age in range(10):
        s = e.state
        ask = s.sales_price.copy()
        prior_role = s.role.copy()
        prior_elastic = s.market.elastic_need.copy()
        efficiency = s.efficiency.copy()
        m, r = step(e,age)
        if m!=json.loads(rows[e.cycle-1]):
            raise ValueError(f"Different trajectory: {folder} {e.cycle}")
        t = as_trades(e)
        production.update(specialization(s,efficiency))
        if len(t)!=m["accepted_trade_count"]:
            raise ValueError("Missing transactions")
        trades += len(t)
        now,after,late_cost = flows(t,s,gross_outflow=cfg.experimental_price_gross_outflow)
        if prior_late is not None:
            points.append(pricing(cfg,s,ask,prior_elastic,prior_late,now,after,late_cost,prior_role))
        prior_late = after
        if r is not None:
            known,_,media = history(past,cfg.population,cfg.goods)
            values = totals(r,t,known,media)
            for name,ids in SLICES.items():
                payments[name].update({k:sum(v[ids]) for k,v in values.items()})
        past.append(observe(t,cfg.population,cfg.goods))
    if start==490:
        check_state(e,folder)
    return dict(trades=trades, pricing=next_three(points), payments=payments,
                production={k:v/10 for k,v in production.items()},
                quintiles=order_diagnostic(points[:-3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--starts", nargs="+",type=int,choices=STARTS,default=STARTS)
    parser.add_argument("--arms", nargs="+",choices=ARMS, default=tuple(ARMS))
    args = parser.parse_args()
    _worker_setup(8)
    binary = digest(native_binary_path())
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                folder = args.root/f"{seed}_{arm}"
                for start in args.starts:
                    dest = folder/f"replay_{start}.json"
                    identity = dict(binary=binary,source=digest(folder/"metrics.jsonl"),
                                    script=digest(Path(__file__)), start=start)
                    if dest.exists() and json.loads(dest.read_bytes())["identity"]==identity:
                        continue
                    report = replay(folder, configuration(seed,arm), start)
                    print(seed,arm,start,report["trades"],report["pricing"]["rare"]["learned"],flush=True)
                    dest.write_text(json.dumps(dict(identity=identity,**report),allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
