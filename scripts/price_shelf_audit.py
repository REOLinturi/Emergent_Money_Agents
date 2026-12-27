"""Audit merchant incentives using the same quantity convention under every policy.

No choice is made from the reconstructed prices. In particular a stock debit
is not an estimate of the customer's net receipt under transfer friction.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades, check_state
from scripts.replay_personal_prices import STARTS, flows
from scripts.run_price_trials import configuration, ARMS
from scripts.compare_price_decisions import ARMS as DEFAULTS
from scripts.price_welfare_audit import opening, prepare, achieved
from scripts.price_households import summarize


def classify(*, stock, need, before_bid, before_ask, bid, ask, floor,
             merchant, previous, bought, sold, deliveries, tolerance, discount):
    """Classify substantive changes separately from floors, transitions and rounding."""
    # More than 0.001% above the higher of the old reservation and the new floor.
    up = bid > before_bid*1.00001
    ask_up = ask > before_ask*1.00001
    discretionary = up & (bid > floor*1.00001)
    learned = ask_up & (ask > (floor/discount)*1.00001)
    cut = bid < before_bid*.99999
    ask_cut = ask < before_ask*.99999
    accumulates = bought > sold + tolerance
    through = (sold > 0) & ~accumulates
    lost = through & (deliveries+tolerance < bought)
    scarce = stock <= need + 1.e-6
    stay = merchant & previous
    mandatory = merchant & up & ~discretionary
    on_minimum = merchant & ask_up & ~learned
    out = Counter()
    for name, mask in {
        "retail": merchant,
        "retained": stay,
        "no_sale": merchant & (sold == 0),
        "stocking": merchant & accumulates,
        "stocking_retained": stay & accumulates,
        "stocking_cut_bid": merchant & accumulates & cut,
        "raise_bid": merchant & up,
        "floor_bid_stocking": mandatory & accumulates,
        "floor_bid_stocking_retained": mandatory & accumulates & stay,
        "floor_bid_stocking_retained_no_sales": mandatory & accumulates & stay & (sold==0),
        "floor_bid_stocking_retained_no_sales_oversupplied": mandatory & accumulates & stay & (sold==0) & ~scarce,
        "floor_bid_stocking_retained_five_pct": mandatory & accumulates & stay & (bid >= before_bid*1.04999),
        "floor_ask_stocking": on_minimum & accumulates,
        "floor_ask_stocking_retained": on_minimum & accumulates & stay,
        "floor_ask_stocking_retained_no_sales": on_minimum & accumulates & stay & (sold==0),
        "floor_ask_stocking_retained_five_pct": on_minimum & accumulates & stay & (ask >= before_ask*1.04999),
        "raise_bid_above_floor": merchant & discretionary,
        "raise_bid_while_stocking": merchant & up & accumulates,
        "raise_bid_while_stocking_above_floor": merchant & discretionary & accumulates,
        "raise_bid_while_stocking_retained_above_floor": stay & discretionary & accumulates,
        "raise_bid_without_sale_above_floor": merchant & discretionary & (sold==0),
        "raise_bid_above_need_above_floor": merchant & discretionary & ~scarce,
        "raise_bid_cut_ask_above_floor": merchant & discretionary & ask_cut,
        "raise_ask": merchant & ask_up,
        "raise_ask_while_stocking": merchant & ask_up & accumulates,
        "raise_ask_while_stocking_above_floor": merchant & learned & accumulates,
        "raise_ask_while_stocking_retained_above_floor": stay & learned & accumulates,
        "raise_ask_without_sale_above_floor": merchant & learned & (sold==0),
        "raise_ask_above_floor": merchant & learned,
        "raise_ask_only_gross_turnover": merchant & learned & lost,
        "raise_bid_only_gross_turnover": merchant & discretionary & lost,
        "scarce_through": merchant & scarce & through,
        "scarce_through_raised_bid": merchant & scarce & through & discretionary,
        "scarce_through_raised_ask": merchant & scarce & through & learned,
        "stock_empty_through": merchant & (stock<=tolerance) & through,
        "stock_empty_through_raise_bid": merchant & (stock<=tolerance) & through & discretionary,
    }.items():
        out[name] = int(mask.sum())
        out["rare_"+name] = int(mask[:,:8].sum())
    return out


def audit(folder, seed, arm, start):
    rows = (folder/"metrics.jsonl").read_bytes().splitlines()
    model = load_checkpoint(folder/f"state_{start}")
    c, s = model.config, model.state
    if (model.cycle != start or c != configuration(seed,arm) or c.experimental_retail_replacement_floor
            or c.legacy_price_floor is not None or c.use_value_price_floor_fraction != 1
            or c.experimental_storage_class_mode != "none" or c.goods != 30):
        raise ValueError(f"Unexpected shelf audit config: {folder}")
    model._inventory_choice_stride = 1_000_000
    prior = None
    counts = Counter()
    welfare, panels = {}, []
    for offset in range(10):
        snapshot = opening(s)
        old = snapshot["purchase_price"],snapshot["sales_price"]
        elasticity = s.market.elastic_need.copy()
        previous = s.role==11
        metrics = _metrics_payload(model.step(),model)
        if metrics != json.loads(rows[model.cycle-1]):
            raise ValueError(f"Different journal: {folder} {model.cycle}")
        t = as_trades(model)
        if len(t) != metrics["accepted_trade_count"]:
            raise ValueError("Incomplete transactions")
        level,diagnostic = prepare(c,snapshot,s.base_need,elasticity,t)
        np.testing.assert_array_equal(level,s.needs_level,err_msg=f"{folder} c{model.cycle}")
        if "observed_between" in snapshot:
            np.testing.assert_array_equal(s.price_observations[...,-1],snapshot["observed_between"])
        welfare[model.cycle] = dict(diagnostic,**achieved(c,s,elasticity,metrics,panels))
        now,late,_ = flows(t,s,gross_outflow=True)
        if offset:
            sold,bought,delivered = [prior[k]+now[k] for k in ("sold","bought","delivered")]
            if np.any(delivered>sold+1.e-6):
                raise ValueError("Delivery exceeds debit")
            # At the price decision, before spoilage and later peer trades.
            stock = s.stock+s.spoilage+late["sold"]-late["bought"]
            need = s.base_need+(s.needs_level[:,None]-1).clip(min=0)*elasticity
            cap = np.maximum(need.astype(float)*c.history,s.stock_limit)
            cap = np.maximum(cap,c.min_trade_quantity)/(1.-float(np.float32(c.spoilage_rate)))**c.history
            floor = (1./s.efficiency.astype(float))*np.minimum(1.,cap/np.maximum(stock,1.e-6))
            merchant = s.role==11
            held = merchant & previous & (stock>need) & (bought>sold+c.min_trade_quantity)
            bid_floor = floor
            if c.experimental_retail_hold_bid:
                if np.any(held & (s.purchase_price>old[0])):
                    raise ValueError("Accumulating intermediary raised its bid")
                bid_floor = np.where(held,np.minimum(floor,old[0]),floor)
                counts["held_below_use_floor"] += int((held & (s.purchase_price<floor*.99998)).sum())
            counts["hold_eligible"] += int(held.sum())
            counts["rising_eligible"] += int((held & (s.purchase_price>old[0]*1.00001)).sum())
            if (np.any(merchant & (s.purchase_price<bid_floor*.99998)) or
                np.any(merchant & (s.sales_price < (floor/c.price_reduction)*.99998))):
                raise ValueError("Invalid reconstructed production floor")
            counts.update(classify(stock=stock,need=need,before_bid=old[0],before_ask=old[1],
                bid=s.purchase_price,ask=s.sales_price,floor=floor,merchant=merchant,
                previous=previous,bought=bought,sold=sold,deliveries=delivered,
                tolerance=c.min_trade_quantity,discount=c.price_reduction))
        prior = late
    if start==490:
        check_state(model,folder)
    return counts,welfare,summarize(panels)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/price_holdout"))
    p.add_argument("--seeds",type=int,nargs="+",default=[2111,2113])
    p.add_argument("--arms",nargs="+",choices=ARMS,default=DEFAULTS)
    p.add_argument("--out",type=Path,default=Path("experiment_results/price_holdout_shelves.json"))
    args = p.parse_args()
    _worker_setup(8)
    report = dict(binary=digest(native_binary_path()),script=digest(Path(__file__)),
                  dependencies={p:digest(Path(__file__).with_name(p)) for p in
                                ("price_welfare_audit.py","price_households.py","replay_personal_prices.py")},
                  panel="Independent ten-period windows; >1% quantity gap, fixed below 0.99; censor both edges.",
                  scope="Same complete private shelf interval under each policy; starts +2..10",
                  trials={})
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                name = f"{seed}_{arm}"
                folder = args.root/name
                samples, welfare, households = {}, {}, {}
                for start in STARTS:
                    samples[str(start)], rows, households[str(start)] = audit(folder,seed,arm,start)
                    welfare.update(rows)
                totals = Counter()
                for values in samples.values():
                    totals.update(values)
                report["trials"][name] = dict(source=digest(folder/"metrics.jsonl"),
                                              samples=samples,totals=totals,welfare=welfare,households=households)
                print(name,totals["retail"],totals["raise_bid_while_stocking_above_floor"],
                      totals["raise_ask_while_stocking_above_floor"],flush=True)
                _atomic_write_json(args.out,report)
