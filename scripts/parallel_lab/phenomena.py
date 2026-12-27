"""Phenomena, not path identity: run paired time series with local information lags.

The exact reference and treatments share populations, budgets, seeds,
availability filters and full active partner/goods counts. Timing includes
engine.step only. A sampled audit is excluded from all time comparisons.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import step
from scripts.benchmark_price_search import check_live, priority
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab.live_edges import CPU
from scripts.parallel_lab import dated_receipts, work_roles, network
from scripts.parallel_lab.screen import set_variant
from scripts.parallel_lab.workers import state_id
from scripts.price_search_continuity import health
from scripts.price_target_material import check_material
from scripts.price_verified import episodes, FIELDS_TO_REPORT
from scripts.trace_inventory_circulation import TRADE


METRICS = (*FIELDS_TO_REPORT, "inventory_trade_volume", "production_time_value",
           "tce_cost_in_time_total", "spoilage_cost_in_time_total",
           "friction_share_of_output_value", "monetary_concentration",
           "retailer_share", "mean_leader_share", "top_specialty", "rare_retailer_share")

ARMS = {
    "live": CPU,
    **{f"desk{k}16":f"lanes+desk16+ready+draw+daily+accounts+inbox+{k}"
       for k in ("visits","own","bothways")},
    **{f"deskday{k}":f"lanes+desk{k}+ready+draw+daily+accounts+inbox" for k in (8,16,24,32)},
    **{f"deskdaywalk{k}":f"lanes+deskserial{k}+ready+draw+daily+accounts+inbox" for k in (8,16,32)},
    **{f"deskdaydraft{k}":f"lanes+desk{k}+ready+draw+daily+accounts+inbox+preflight" for k in (8,16,32)},
    **{f"deskdraw{k}":f"lanes+desk{k}+ready+draw" for k in (8,16,24,32)},
    **{f"deskdraft{k}":f"lanes+desk{k}+ready+draw+preflight" for k in (8,16,24,32)},
    **{f"deskwalk{k}":f"lanes+deskserial{k}+ready+draw" for k in (8,16,24,32)},
    **{f"deskfixed{k}":f"lanes+deskserial{k}+ready" for k in (8,16,24,32)},
    **{f"deskready{k}":f"lanes+desk{k}+ready" for k in (4,8,12,16,24,32,48,64)},
    **{f"desk{k}":f"lanes+desk{k}" for k in (1,2,4,8,12,16,24,32)},
    **{f"deskserial{k}":f"lanes+deskserial{k}" for k in (2,4,8,12,16,24,32)},
    "news": CPU+"+news",
    "list1": CPU.replace("cpu32", "cpu1")+"+draft+follow+bound+shopping",
    "list8": CPU.replace("cpu32", "cpu8")+"+draft+follow+bound+shopping",
    "list16": CPU.replace("cpu32", "cpu16")+"+draft+follow+bound+shopping",
    "list32": CPU+"+draft+follow+bound+shopping",
    "dusk": CPU+"+news+evening+hcpu",
    "duskserial": CPU+"+news+evening+hserial",
    "duskcuda": CPU+"+news+evening+hcuda",
    "owners": CPU+"+howner",
    "newsowners": CPU+"+news+howner",
}


BOOKS = {"close":"+accounts", "fifo":"+inbox", "books":"+accounts+inbox"}
for _prefix in ("desk1","deskserial8","deskready16","deskready32","deskdraw16","deskdraw32","deskwalk16","deskfixed16",
                "deskdraft8","deskdraft16","deskdraft32","deskwalk8","deskwalk32","deskdraw8"):
    for _suffix,_setting in BOOKS.items():
        ARMS[_prefix+_suffix] = ARMS[_prefix]+_setting


def receipts(data, rounding_buffer):
    """Reconstruct f64 transfers from the actual accepted attempt log, in order."""
    if data.ndim != 2 or data.shape[1] != 13 or not np.isfinite(rounding_buffer) or rounding_buffer < 0:
        raise ValueError("Invalid trace layout or buffer")
    if not np.isfinite(data).all():
        raise ValueError("Invalid live agreement")
    rows = data[data[:, 6] == 0]
    t = np.zeros(len(rows), dtype=TRADE)
    for name, pos in (("actor", 0), ("peer", 2), ("x", 3), ("y", 5)):
        t[name] = rows[:, pos]
    t["inventory"] = rows[:, 1] == 1
    t["x_net"] = rows[:, 9]
    t["y_net"] = rows[:, 9]*rows[:, 10]
    t["x_gross"] = t["x_net"]/np.maximum(rows[:, 11], np.float32(1.e-6))
    t["y_gross"] = t["y_net"]/np.maximum(rows[:, 12], np.float32(1.e-6))
    # Each feasible amount is capped at maximum *before* subtracting the
    # trading buffer and rounding to f32. Monotonicity gives an exact cap.
    upper = (rows[:, 8] - rounding_buffer).astype(np.float32).astype(np.float64)
    if (np.any(rows[:, 7] <= 0.) or np.any(t["x"] == t["y"])
            or np.any(rows[:, 9:] <= 0.) or np.any(rows[:, 11:] > 1.) or np.any(rows[:, 9] > upper)):
        raise ValueError("Invalid live agreement")
    return t


def private_gain(t, before, state, closed=None):
    a, b, x, y = (t[key] for key in ("actor", "peer", "x", "y"))
    bid, ask = before
    # The counterparty may already have published new private reservation prices.
    new = a > b if closed is None else closed
    peer_bid = np.where(new, state.purchase_price[b, y], bid[b, y])
    peer_ask = np.where(new, state.sales_price[b, x], ask[b, x])
    own = np.where(t["inventory"], np.minimum(bid[a, x], ask[a, x]), bid[a, x])
    benefit = own*t["x_net"]
    other = peer_bid*t["y_net"]
    paid = ask[a, y]*t["y_gross"]
    given = peer_ask*t["x_gross"]
    relative = np.maximum(1.-benefit/paid, 1.-other/given)
    if not np.isfinite(relative).all() or np.any(relative > 1.e-5):
        raise ValueError(f"Reservation breach at deal {int(np.argmax(relative))}: {relative.max()}")
    # Repeated use with different payment recipients and for different needs
    # in the consumption basket. A proxy, not ownership chains or intent.
    pay = ~t["inventory"]
    position = a[pay].astype(np.int64)*state.stock.shape[1]+y[pay]
    ids, inv = np.unique(position, return_inverse=True)
    broad = np.ones(len(ids), dtype=bool)
    for detail in (b[pay], x[pay]):
        lo = np.full(len(ids), np.iinfo(np.int32).max, np.int32)
        hi = np.full(len(ids), -1, np.int32)
        np.minimum.at(lo, inv.reshape(-1), detail)
        np.maximum.at(hi, inv.reshape(-1), detail)
        broad &= hi > lo
    diverse = broad[inv.reshape(-1)]
    rare = y[pay] < (state.stock.shape[1]+3)//4
    return dict(trades=len(t), losses=int((relative>0).sum()), worst_fraction=float(relative.max(initial=0.)),
                worst_amount=float(np.maximum(paid-benefit, given-other).max(initial=0.)),
                consumption_payments=len(position), multiple_receivers_goods=int(diverse.sum()),
                rare_multiple=int((diverse & rare).sum()), paying_positions=len(ids),
                broad_positions=int(broad.sum()))


def sample(e, workers, *, flows=False):
    s = e.state
    network_opening=network.snapshot(e) if getattr(e,"_study_links",False) else None
    before = s.purchase_price.copy(), s.sales_price.copy()
    initial, skill = s.stock.copy(), s.efficiency.copy()
    e._trace_price_attempts = True
    try:
        snap, data = step(e, "optimized", workers)
    finally:
        e._trace_price_attempts = False
        if hasattr(e,"_price_attempts"):
            del e._price_attempts
    t = receipts(data, e.config.trade_rounding_buffer)
    if len(t) != snap.accepted_trade_count:
        raise ValueError("Incomplete audit")
    e._dated_proof=None
    closed=None
    if hasattr(e,"_desk_calendar"):
        closed,proof=dated_receipts.verify(e,initial,skill,t,np.asarray(e._desk_calendar),
                                          np.asarray(e._desk_receipts).reshape(-1,3))
        del e._desk_receipts,e._desk_calendar
        e._dated_proof={k:v for k,v in proof.items() if k not in ("balance","delivered")}
    elif getattr(e,"_desk_daily",False):
        raise ValueError("Missing daily order")
    else:
        original = check_material(e, initial, skill, t, _metrics_payload(snap, e))
        # Also audit the serial path in posting order, not one type of
        # entry at a time. This makes its rounding residual comparable.
        calendar, slips = dated_receipts.serial(t,len(initial))
        closed,proof=dated_receipts.verify(e,initial,skill,t,calendar,slips)
        if proof["delivered"]!=original["delivered"]:
            raise ValueError("Serial consumption reconstruction disagrees")
    private = private_gain(t, before, s,closed)
    if network_opening is not None:
        private["graph"]=network.inspect(e,network_opening,t,data,before,closed)
    if flows:
        private.update(work=work_roles.time_use(s.produced_this_period,skill,e.config.cycle_time_budget),
                       goods=work_roles.relay(t,initial,s.produced_this_period,closed))
    excess = data[data[:, 6]==0, 9] - data[data[:, 6]==0, 8]
    return snap, dict(cycle=e.cycle, balance=proof["balance"]["max_balance_share"],
                      max_physical_residual=proof["balance"]["max_balance"],
                      rounded_up=int((excess>0.).sum()), maximum_rounding=float(excess.max(initial=0.)),
                      delivered=proof["delivered"], trace=hashlib.sha256(data.tobytes()).hexdigest(),
                      **private)


def observe(e, snap, record=None):
    s = e.state
    m = _metrics_payload(snap, e) if record is None else dict(record)
    made = s.produced_this_period
    total = made.sum(axis=0, dtype=np.float64)
    peak = made.max(axis=0)
    # Concentration in physical production of each good. A second statistic
    # measures the main product share of an agent's physical output, not time.
    leading = np.divide(peak, total, out=np.zeros_like(total), where=total>0.)
    personal = made.sum(axis=1, dtype=np.float64)
    specialty = np.divide(made.max(axis=1), personal, out=np.zeros_like(personal), where=personal>0.)
    retail = s.role == 11
    m.update(retailer_share=float(retail.mean()), mean_leader_share=float(leading.mean()),
             top_specialty=float(specialty.mean()), rare_retailer_share=float(retail[:, :25].mean()))
    values = {k:float(m[k]) for k in METRICS}
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Nonfinite economic data")
    return dict(cycle=e.cycle, **values)


def episodes_of(y, width, offset=0):
    blocks = (len(y)-offset)//width
    if blocks < 2:
        return None
    curve = np.asarray(y)[offset:offset+width*blocks].reshape(blocks, width).mean(axis=1)
    events = []
    for peak,low,back in episodes(curve):
        fall = float(1-curve[low]/curve[peak]) if curve[peak]>0 else 0.
        if fall >= 0.05-1.e-12:
            events.append(dict(drop=fall, peak=int(peak*width+offset), low=int(low*width+offset),
                               back=int(back*width+offset) if back is not None else None))
    return dict(events=events, worst=max((r["drop"] for r in events), default=0.),
                recovered=sum(r["back"] is not None for r in events), count=len(events))


def describe(rows, burn):
    signals = ("living_standard_mean", "living_standard_median", "production_total", "accepted_trade_volume")
    x = rows[burn:]
    levels = {k:np.array([r[k] for r in x]) for k in METRICS}
    result = dict(mean={k:float(v.mean()) for k, v in levels.items()},
                  std={k:float(v.std()) for k, v in levels.items()},
                  last={k:float(v[-min(50, len(x)):].mean()) for k, v in levels.items()})
    result["drawdowns"] = {k:{f"{w}/{o}":episodes_of(levels[k], w, o)
                                for w, o in ((5, 0), (10, 0), (10, 5), (20, 0))} for k in signals}
    return result


def launch(name, seed, path, args):
    set_variant(ARMS[name])
    if path:
        e = load_checkpoint(path)
        key = digest(path/"checkpoint_latest.npz")
    else:
        e = SimulationEngine.create(scaled_config(seed, "retail", args.population, 100, 100))
        key = str(seed)
    c = e.config
    mode={"deskvisits16":"Visits","deskown16":"Own","deskbothways16":"Both"}.get(name,"Reference")
    e._study_links=getattr(args,"graph",False) or mode!="Reference"
    if mode!="Reference":
        e._allow_cold_book=True
    if ((c.goods, c.acquaintances, c.active_acquaintances, c.demand_candidates, c.supply_candidates)
            != (100,)*5 or c.experimental_consumption_rule != "proportional"
            or not c.experimental_session_replan_after_trade or not c.experimental_stock_f64):
        raise ValueError("This trial requires full 100/100, stock_f64, proportional consumption and replan")
    panel = dict(arm=name, path=str(path) if path else None, source=key, config=asdict(c), start=e.cycle,
                 rows=[], audits=[], settings=ARMS[name])
    times = []
    drafts = np.zeros(12, dtype=np.uint64)
    advanced = np.zeros(2,dtype=np.uint64)
    planned = np.zeros(7,dtype=np.uint64)
    desk = np.zeros(18, dtype=np.uint64)
    queue = None
    for i in range(args.steps):
        if i in (0, args.steps-1) or args.audit and (i+1) % args.audit == 0:
            snap, proof = sample(e, args.workers, flows=args.flows)
            panel["audits"].append(proof)
            if e._dated_proof is not None:
                panel.setdefault("postings",[]).append(e._dated_proof)
            elapsed = None
        else:
            t = perf_counter()
            snap = e.step()
            elapsed = perf_counter()-t
            times.append(elapsed)
        if not check_live(e) or e._parallel_news != ("+news" in ARMS[name]) or (
                getattr(e,"_parallel_evening",False) != ("+evening" in ARMS[name])
                or e._parallel_shopping != name.startswith("list")):
            raise ValueError("Missing or incorrect treatment")
        if ("owners" in name or name.startswith("dusk")) and e._parallel_groups[1] != c.population:
            raise ValueError("Not every owner participated")
        if e._native_basket_execution["rayon_workers"] != args.workers:
            raise ValueError("Wrong pool size")
        if name.startswith("desk"):
            if getattr(e,"_desk_mode","Reference")!=mode:
                raise ValueError("Wrong contact formation policy")
            if getattr(e,"_desk_daily",False)!=("+daily" in ARMS[name]):
                raise ValueError("Unexpected calendar")
            if getattr(e,"_desk_draw",False)!=("+draw" in ARMS[name]):
                raise ValueError("Unexpected dispatch order")
            d = np.asarray(e._parallel_counter, dtype=np.uint64)
            if tuple(getattr(e, "_desk_options", (False,False))) != (
                    "+accounts" in ARMS[name], "+inbox" in ARMS[name]):
                raise ValueError("Unrecognised posting mode")
            if d[1] != c.population or d[13] != snap.accepted_trade_count or d[14] != snap.proposed_trade_count:
                raise ValueError("Incomplete desk")
            if "+preflight" in ARMS[name]:
                planned+=np.asarray(e._desk_preflight,dtype=np.uint64)
            desk += d
            advanced += np.asarray(e._desk_advanced,dtype=np.uint64)
            z = np.asarray(e._parallel_queue, dtype=np.uint64).reshape(-1,5)
            queue = z if queue is None else queue+z
        health(e)
        drafts += np.asarray(e._parallel_draft, np.uint64)
        panel["rows"].append(dict(step=elapsed, **observe(e, snap)))
        if (i+1)%50 == 0 or i == args.steps-1:
            print(key[:9], name, i+1, round(float(panel["rows"][-1]["living_standard_mean"]), 3), flush=True)
    panel.update(draft=[int(x) for x in drafts], final=state_id(e, _metrics_payload(snap, e)),
                 metrics=describe(panel["rows"], args.burn),
                 timing=dict(n=len(times), median=median(times) if times else None,
                             mean=sum(times)/len(times) if times else None))
    if queue is not None:
        panel.update(desk=desk.tolist(), queue=queue.tolist(), advanced=advanced.tolist())
    if "+preflight" in ARMS[name]:
        if not planned[0] and c.population>200:
            raise ValueError("No provisional plans")
        panel["preflight"]=planned.tolist()
    if mode!="Reference":
        panel["temporary_book"]=mode
        if mode!="Visits":
            panel["book_sha"]=hashlib.sha256(e._desk_scores).hexdigest()
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--burn", type=int, default=0)
    parser.add_argument("--audit", type=int, default=25)
    parser.add_argument("--workers", type=int, default=8, choices=(1, 2, 4, 8))
    parser.add_argument("--graph",action="store_true",help="Include directed network diagnostics")
    parser.add_argument("--flows", action="store_true", help="Measure work and conservation bounds only on audit dates")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    parser.add_argument("--seeds", nargs="*", type=int, default=[])
    parser.add_argument("--checkpoints", nargs="*", type=Path, default=[])
    parser.add_argument("--population", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (0 <= args.burn < args.steps and args.audit>=0 and 101 <= args.population <= 10000
            and bool(args.seeds) != bool(args.checkpoints) and len(args.arms) == len(set(args.arms))):
        parser.error("Choose seeds or checkpoints, a valid burn-in and unique arms")
    if args.out.exists() or len(set(args.seeds)) != len(args.seeds) or len(set(args.checkpoints)) != len(args.checkpoints):
        parser.error("Use a new destination and unique sources")
    _worker_setup(args.workers)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    data = dict(scope=__doc__, script=digest(Path(__file__)), binary=digest(native_binary_path()),
                workers=args.workers, priority=priority(), controls=args.arms, burn=args.burn,
                audit_interval=args.audit, steps=args.steps, panels=[], graph=args.graph,
                graph_script=digest(Path(network.__file__)),
                flow_script=digest(Path(work_roles.__file__)) if args.flows else None)
    with AwakeGuard():
        for i, item in enumerate(args.seeds or args.checkpoints):
            order = args.arms[i%len(args.arms):]+args.arms[:i%len(args.arms)]
            panels = {}
            for name in order:
                row = launch(name, item if args.seeds else None, item if args.checkpoints else None, args)
                panels[name] = row
                data["panels"].append(row)
                _atomic_write_json(args.out, data)
            matches = [(x, x+s) for x in ("desk1", "deskserial8", "deskwalk16","deskfixed16") for s in BOOKS]
            matches.extend((f"deskwalk{k}"+suffix,f"deskdraft{k}"+suffix)
                           for k in (8,16,24,32) for suffix in ("",*BOOKS))
            matches.extend((f"deskdaywalk{k}",f"deskdaydraft{k}") for k in (8,16,32))
            for x, y in (*matches, ("live", "desk1"), ("live", "owners"), ("news", "newsowners"), ("live", "list1"),
                         ("duskserial", "dusk"), ("dusk", "duskcuda")):
                if x in panels and y in panels:
                    if x.startswith("desk") and panels[x].get("postings")!=panels[y].get("postings"):
                        raise ValueError(f"Different trade ordering {x} vs {y}")
                    if panels[x]["final"] != panels[y]["final"] or panels[x]["audits"] != panels[y]["audits"]:
                        raise ValueError(f"Different execution of the same treatment {x} vs {y}")


if __name__ == "__main__":
    main()
