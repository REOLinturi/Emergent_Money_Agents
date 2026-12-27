"""Reconstruct raw private sales observations from settled legs, never updating prices."""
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
from scripts.run_price_trials import configuration, ROOT, SEEDS

F = np.float32
EPS = F(1e-6)


def credits(t, prices, published, complete=False):
    """Use only the two contemporaneous quotes and the four delivered/debited legs."""
    a, b, x, y = (t[k] for k in ("actor", "peer", "x", "y"))
    bid, ask = prices
    cb, cs = published
    late = a > b
    buy_a = np.where(t["inventory"], np.minimum(bid[a,x],ask[a,x]), bid[a,x])
    buy_b = np.where(late, cb[b,y], bid[b,y])
    sell_a = ask[a,y]
    sell_b = np.where(late, cs[b,x], ask[b,x])
    ratio = (t["y_net"]/t["x_net"]).astype(F)
    tx = (t["x_net"]/t["x_gross"]).astype(F)
    acquired_cost = (t["y_gross"]/t["x_net"]).astype(F)
    gain_a = buy_a / np.maximum(EPS, sell_a * acquired_cost)
    gain_b = buy_b * ratio / np.maximum(EPS, sell_b / np.maximum(EPS, tx))
    # Rust checks the sqrt as a double, then casts to f32 for the multiplication.
    both = (gain_a > 1.) & (gain_b > 1.)
    def value(sell, gain):
        return np.where(both | complete, sell*np.sqrt(np.maximum(gain,EPS)), F(0))
    return (value(sell_a,gain_a), value(sell_b,gain_b), both,
            buy_a / np.sqrt(np.maximum(gain_a, EPS)), buy_b / np.sqrt(np.maximum(gain_b, EPS)))


def inflow(t, va, vb, old_role, s, initial, discount):
    """Rebuild the decaying ledger, but measure undiscounted receipts on both legs."""
    a,b,x,y = (t[k] for k in ("actor", "peer", "x", "y"))
    late = a > b
    inv = t["inventory"]
    x_value, y_value = t["x_net"]*va, t["y_net"]*vb
    def book(index,good,amount,mask):
        np.add.at(initial,(index[mask],good[mask]),amount[mask].astype(F))
    book(b,y,y_value,~late)
    book(a,x,x_value,inv)
    initial *= F(discount)
    book(b,y,y_value,late)
    np.testing.assert_array_equal(initial,s.recent_inventory_inflow_value)
    owner = np.concatenate((a[inv],b))
    goods = np.concatenate((x[inv],y))
    value = np.concatenate((x_value[inv],y_value))
    role = np.concatenate((old_role[a[inv],x[inv]],np.where(late,s.role[b,y],old_role[b,y])))
    held = s.role[owner,goods]
    out = Counter()
    for label,mask in (("all",goods>=0),("then",role==11),("close",held==11)):
        out[label+"_inflow"] = float(value[mask].sum())
        out[label+"_rare_inflow"] = float(value[mask & (goods<8)].sum())
        out[label+"_acquisitions"] = int(mask.sum())
        out[label+"_rare_acquisitions"] = int((mask & (goods<8)).sum())
    return out


def periods(t, va, vb, pending):
    a, b, x, y = (t[k] for k in ("actor", "peer", "x", "y"))
    late = a > b
    observed, counts = pending
    pending = tuple(np.zeros_like(v) for v in pending)
    def record(target, i, g, value):
        np.add.at(target[0], (i,g), value)
        np.add.at(target[1], (i,g), 1)
    # First the passive sales before this turn, then our own transactions.
    record((observed, counts), b[~late],x[~late],vb[~late])
    record((observed, counts), a,y,va)
    record(pending, b[late],x[late],vb[late])
    return (observed,counts),pending


def increases(cfg, state, old, elasticity, prior, early, late, observed):
    """Check all eligible four-period decisions with the normal production floor."""
    values, times = observed
    qty = prior["sold"]+early["sold"]
    received = prior["bought"]+early["bought"]
    stock = state.stock+state.spoilage+late["sold"]-late["bought"]
    need = state.base_need+(state.needs_level[:,None]-1).clip(min=0)*elasticity
    capacity = np.maximum(need.astype(float)*cfg.history, state.stock_limit)
    capacity /= (1.-float(F(cfg.spoilage_rate)))**cfg.history
    production = 1./state.efficiency.astype(float)
    floor = production*np.minimum(1.,capacity/np.maximum(stock,EPS))/cfg.price_reduction
    base = np.maximum(old, floor.astype(F))
    through = (qty>0) & (qty+cfg.min_trade_quantity>=received)
    eligible = (state.role==11) & (stock<=need) & through & (times>1)
    current = (values+base)/(1+times).astype(F)
    upward = eligible & (current>base)
    # History must refer to the three PREVIOUS periods, not this turn.
    one_period = state.sales_price.copy()
    one_period[upward] = np.minimum(cfg.price_leap*base[upward].astype(float),current[upward])
    return upward,base,one_period


def payment_interval(t, old, published, alternate):
    """Price condition of the same accepted consumption leg, not a new plan.

    The initiator still uses its previous ask. Only this ask is replaced.
    """
    t = t[~t["inventory"]]
    a,b,x,y = (t[k] for k in ("actor", "peer", "x", "y"))
    late = a > b
    bid = old[0][a,x]
    peer_ask = np.where(late,published[1][b,x],old[1][b,x])
    peer_bid = np.where(late,published[0][b,y],old[0][b,y])
    tx = (t["x_net"]/t["x_gross"]).astype(F)
    ty = (t["y_net"]/t["y_gross"]).astype(F)
    left = peer_bid/np.maximum(EPS,peer_ask)*tx
    denom = np.maximum(bid*ty,EPS)
    actual, alt = old[1][a,y], alternate[a,y]
    if np.any(left <= actual/denom):
        raise ValueError("Accepted payment without a positive f32 score")
    result = Counter()
    for label, region in (("rare",y<8),("other",y>=8)):
        for key, mask in (("payments",region), ("higher",region & (alt > actual)),
                          ("lower",region & (alt < actual)), ("closed",region & (left <= alt/denom))):
            result[label+"_"+key] = int(mask.sum())
            result[label+"_"+key+"_value"] = float((actual[mask]*t["y_gross"][mask]).sum())
    return result


def verify_step(e, last=None):
    s, cfg = e.state, e.config
    if (cfg.experimental_retail_price_window != 4 or cfg.experimental_retail_replacement_floor
            or cfg.experimental_storage_class_mode != "none" or cfg.use_value_price_floor_fraction != 1
            or cfg.legacy_price_floor is not None):
        raise ValueError("This audit is for the four-period production-floor experiment")
    old = s.purchase_price.copy(), s.sales_price.copy()
    roles = s.role.copy()
    initial = s.recent_inventory_inflow_value.copy()
    elasticity = s.market.elastic_need.copy()
    pending = s.sum_period_sales_value.copy(), s.sales_times.copy()
    book = s.price_observations[...,2:8].copy()
    carry = dict(sold=s.price_observations[...,0].copy(), bought=s.price_observations[...,1].copy())
    metrics = _metrics_payload(e.step(),e)
    t = as_trades(e)
    if metrics["accepted_trade_count"] != len(t):
        raise ValueError("Missing transactions")
    complete = cfg.experimental_complete_price_observations
    va, vb, ok, pa, pb = credits(t, old, (s.purchase_price,s.sales_price), complete)
    received = inflow(t,pa,pb,roles,s,initial,cfg.activity_discount)
    if last is not None:
        received.update(payment_interval(t,old,(s.purchase_price,s.sales_price),last))
    observed, pending = periods(t, va, vb, pending)
    expected = s.price_observations
    np.testing.assert_array_equal(expected[...,4:8],book[...,:4])
    np.testing.assert_array_equal(expected[...,3],observed[1])
    np.testing.assert_array_equal(s.sales_times,pending[1])
    np.testing.assert_array_equal(expected[...,2],observed[0])
    np.testing.assert_array_equal(s.sum_period_sales_value,pending[0])
    early, late, _ = flows(t,s,gross_outflow=cfg.experimental_price_gross_outflow)
    up, b, alternate = increases(cfg,s,old[1],elasticity,carry,early,late,observed)
    selected = np.where(up)
    anchor = b[selected].astype(float)
    hist = book[selected]
    if len(anchor):
        cap = anchor * cfg.price_leap
        now = np.minimum(cap, (anchor+observed[0][selected])/(1+observed[1][selected]))
        prior = np.minimum(cap[:,None],(anchor[:,None]+hist[:,::2])/(1.+hist[:,1::2]))
        result = np.maximum(anchor, (now+prior[:,2]+prior[:,1]+prior[:,0])/4.).astype(F)
        np.testing.assert_allclose(s.sales_price[selected],result,rtol=2e-7,atol=0.)
    missing = (~ok) & (not complete)
    received.update(trades=len(t), uncredited=int(missing.sum()),
                            boundary=int((~ok).sum()),
                            rare_actor_uncredited=int(((t["y"]<8)&missing).sum()),
                            uncredited_inventory=int((t["inventory"]&missing).sum()),
                            upward=len(anchor), rare_upward=int((selected[1]<8).sum()),
                            prior_quiet=int((hist[:,1::2]==0).all(axis=1).sum()),
                            retained_base=int((s.sales_price[selected]==b[selected]).sum()))
    return metrics, received, alternate


def audit(folder, seed, arm, start):
    rows = (folder/"metrics.jsonl").read_bytes().splitlines()
    e = load_checkpoint(folder/f"state_{start}")
    if e.config != configuration(seed,arm) or e.cycle != start:
        raise ValueError("Wrong checkpoint")
    e._inventory_choice_stride = 1_000_000
    counts = Counter()
    last = None
    for _ in range(10):
        metrics, rec, last = verify_step(e,last)
        if metrics != json.loads(rows[e.cycle-1]):
            raise ValueError(f"Different trajectory {folder} {e.cycle}")
        counts.update(rec)
    if start==490:
        check_state(e,folder)
    return counts


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--arms",nargs="+",default=["window","delivery","single"])
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    report = dict(binary=digest(native_binary_path()),script=digest(Path(__file__)),trials={})
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                name = f"{seed}_{arm}"
                folder = args.root/name
                samples = {}
                for start in STARTS:
                    samples[start] = audit(folder,seed,arm,start)
                counts = sum(samples.values(),Counter())
                report["trials"][name] = dict(source=digest(folder/"metrics.jsonl"),
                                              samples=samples,totals=counts)
                print(name,counts,flush=True)
                _atomic_write_json(args.out,report)
