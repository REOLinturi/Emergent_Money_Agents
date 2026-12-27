"""What was feasible before, not merely after, the last payment?

Only a later actor and an already chosen direct contact in the same round.
An opening opportunity is a one-deal witness, not welfare lost. No decision
or simulated inventory is changed by the audit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live
from scripts.mature_capture import as_trades, check_state
from scripts.price_shelf_friction import (classify, record, KEYS, sources)
from scripts.price_supplier_demand import (STAGES, OPENING, pick, put, tables, observe, finish,
                                           validate, signature, verify_reference, verify_focus)
from scripts.run_price_trials import decision_hashes

FIELDS = (
    "visits", "first_target", "first_stocked", "first_barter", "closed", "still_wanted",
    "new_target", "new_supply", "both_stocked", "neither_has_payment", "lost_payments",
    "initially_acceptable", "neither_accepted", "acceptance_lost", "initial_deal",
    "same_x", "different_x", "missed", "missed_depleted", "missed_still_held",
    "missed_no_room", "missed_room", "missed_one", "missed_many", "missed_only_g0",
    "missed_only_rare", "missed_only_common", "missed_mixed", "g0_possible", "g0_used",
    "rare_possible", "rare_used", "first_y_waiver", "first_g0_waiver",
    "first_rare_waiver", "first_common_waiver", "last_y_waiver", "last_g0_waiver",
    "last_rare_waiver", "last_common_waiver", "missed_paid_same_partner",
    "missed_paid_elsewhere", "missed_partner_mix", "missed_offers_zero", "last_g0_only_y",
)


def payment_masks(raw, d, events):
    n = len(d["x"])
    if raw.ndim != 1 or raw.size != 5*n or raw.dtype != np.uint32 or (raw >= 1 << 30).any():
        raise ValueError("Invalid payment masks")
    pay, joint, price, feasible, waived = raw.reshape(-1,5).T
    if (np.any(joint & ~pay) or np.any(price & ~joint) or np.any(feasible & ~joint)
            or np.any(waived & ~price) or np.any(pay & (np.uint32(1) << d["x"].astype(np.uint32)))):
        raise ValueError("Impossible payment membership")
    for observed, expected in ((pay,d["pay"]), (joint,d["joint"]), (feasible,events["actual"])):
        np.testing.assert_array_equal(observed != 0, expected)
    np.testing.assert_array_equal((waived != 0) & ~events["actual"],events["net_y"])
    return pay, joint, feasible, waived


def trade_bits(who, product, size):
    result = np.zeros(size, dtype=np.uint32)
    np.bitwise_or.at(result,who,np.uint32(1) << product.astype(np.uint32))
    return result


def group_by_partner(keys, goods, q):
    ids, inv = np.unique(keys, return_inverse=True)
    mask = trade_bits(inv, goods, len(ids)+1)
    idx = np.searchsorted(ids,q)
    # Even absent IDs larger than the maximum have a safe sentinel.
    exists = np.r_[ids,-1][idx] == q
    return np.where(exists, mask[idx], np.uint32(0))


def observations(n, trade, d, end, opening, closing, raw1, raw2):
    for k in ("a","b","x","phase","gate","maximum"):
        np.testing.assert_array_equal(d[k],end[k],strict=True,err_msg=k)
    if np.any(d["attempts"] != 0):
        raise ValueError("Late opening")
    p, j, feasible, y_first = payment_masks(raw1,d,opening)
    q, keep, _, y_last = payment_masks(raw2,end,closing)
    actor, peer, x = d["a"], d["b"], d["x"]
    stage = d["phase"] == 1
    who = trade["actor"].astype(np.int64) + trade["inventory"].astype(np.int64)*n
    pair = who*n + trade["peer"]
    pos = actor + n*stage
    paired = pos*n + peer
    actual = trade_bits(who,trade["x"],2*n)[pos]
    paid = trade_bits(who,trade["y"],2*n)[pos]
    received_here = group_by_partner(pair,trade["x"],paired)
    paid_here = group_by_partner(pair,trade["y"],paired)
    mask = np.uint32(1) << x.astype(np.uint32)
    got_x = (mask & actual) != 0
    same = (mask & received_here) != 0
    if np.any(same & ~got_x) or np.any(paid_here & ~paid):
        raise ValueError("Partner ledger outside personal ledger")
    left = closing["available"]
    common = left & opening["available"]
    if np.any(common & ((p & ~q) & ~paid != 0)):
        raise ValueError("Money disappeared without a corresponding debit")
    if np.any(common & ((j & q & ~keep) & ~paid_here != 0)):
        raise ValueError("Closing acceptance lost without a credit to the supplier")

    opportunity = common & (feasible != 0)
    missed = opportunity & ~got_x
    exhausted = missed & ((feasible & q) == 0)
    transfer = (feasible & paid_here) != 0
    others = (feasible & ~paid_here & paid) != 0
    if np.any(exhausted & ~(transfer | others)):
        raise ValueError("Unexplained disappearance")
    multiple = (feasible & (feasible - np.uint32(1))) != 0
    rare = (feasible & 255) != 0
    common_payment = (feasible >> np.uint32(8)) != 0
    zero = (feasible & 1) != 0
    first_waive = opening["available"] & ~opening["actual"]
    last_waive = closing["available"] & ~closing["actual"]
    if np.any((x == 0) & (((y_first | y_last) & 1) != 0)):
        raise ValueError("Cannot pay for a good with itself")
    result = dict(
        visits=np.ones(len(x), bool), first_target=d["wants"], first_stocked=opening["available"],
        first_barter=opening["actual"], closed=opening["actual"] & ~left,
        still_wanted=left, new_target=left & ~d["wants"], new_supply=left & d["wants"] & d["out"],
        both_stocked=common, neither_has_payment=common & (p == 0) & (q == 0),
        lost_payments=common & (p != 0) & (q == 0), initially_acceptable=common & (j != 0),
        neither_accepted=common & (j == 0) & (keep == 0), acceptance_lost=common & (j != 0) & (keep == 0),
        initial_deal=opportunity, same_x=opportunity & same, different_x=opportunity & got_x & ~same,
        missed=missed, missed_depleted=exhausted, missed_still_held=missed & ~exhausted,
        missed_no_room=missed & ~exhausted & ((feasible & keep) == 0),
        missed_room=missed & ((feasible & keep) != 0),
        missed_one=missed & ~multiple, missed_many=missed & multiple,
        missed_only_g0=missed & (feasible == 1), missed_only_rare=missed & rare & ~common_payment,
        missed_only_common=missed & common_payment & ~rare,
        missed_mixed=missed & rare & common_payment, g0_possible=opening["actual"] & zero,
        g0_used=missed & zero & ((paid & 1) != 0), rare_possible=opening["actual"] & rare,
        rare_used=missed & ((feasible & paid & 255) != 0),
        first_y_waiver=first_waive & (y_first != 0),
        first_g0_waiver=first_waive & ((y_first & 1) != 0),
        first_rare_waiver=first_waive & ((y_first & 255) != 0),
        first_common_waiver=first_waive & ((y_first >> np.uint32(8)) != 0),
        last_y_waiver=last_waive & (y_last != 0),
        last_g0_waiver=last_waive & ((y_last & 1) != 0),
        last_rare_waiver=last_waive & ((y_last & 255) != 0),
        last_common_waiver=last_waive & ((y_last >> np.uint32(8)) != 0),
        missed_paid_same_partner=exhausted & transfer & ~others,
        missed_paid_elsewhere=exhausted & others & ~transfer,
        missed_partner_mix=exhausted & transfer & others,
        missed_offers_zero=exhausted & (q == 0),
        last_g0_only_y=last_waive & (y_last == 1))
    if set(result) != set(FIELDS):
        raise ValueError("Missing or unexpected field")
    return result


def validate_counts(count):
    if (set(count) != set(FIELDS) or any(type(v) is not int or v<0 for v in count.values())):
        raise ValueError("Invalid measures")
    for parent, items in (
            ("still_wanted", ("new_target","new_supply","both_stocked")),
            ("first_barter", ("closed","initial_deal")),
            ("initial_deal", ("same_x","different_x","missed")),
            ("missed", ("missed_one","missed_many")),
            ("missed", ("missed_only_rare","missed_only_common","missed_mixed")),
            ("missed", ("missed_depleted","missed_still_held")),
            ("missed_still_held", ("missed_no_room","missed_room")),
            ("missed_depleted", ("missed_paid_same_partner","missed_paid_elsewhere","missed_partner_mix"))):
        if count[parent] != sum(count[k] for k in items):
            raise ValueError(f"Incorrect partition: {parent}")
    for path in ("first_barter first_stocked first_target visits", "still_wanted visits",
                 "initial_deal initially_acceptable both_stocked", "acceptance_lost initially_acceptable",
                 "g0_possible rare_possible first_barter", "missed_only_g0 missed_only_rare missed",
                 "g0_used rare_used missed", "missed_offers_zero missed_depleted",
                 "first_g0_waiver first_rare_waiver first_y_waiver first_stocked",
                 "last_g0_only_y last_g0_waiver last_rare_waiver last_y_waiver still_wanted"):
        seq = path.split()
        if any(count[a] > count[b] for a,b in zip(seq,seq[1:])):
            raise ValueError(f"Invalid nested totals: {path}")


def record_transition(e, trade, leaders, crossings):
    n,m = e.config.population,e.config.goods
    def parse(rows):
        return validate(rows,e._shelf_selection,e._shelf_spare.reshape(n,m),
                        e._shelf_idle.reshape(n,m),None)

    a, b = parse(e._shelf_opening), parse(e._shelf_rows)
    before, after = classify(a,e._shelf_costs), classify(b,e._shelf_friction)
    observations_by_key = observations(n,trade,a,b,before,after,e._shelf_first,e._shelf_last)
    x = a["x"]
    for k,target in leaders.items():
        relevant = a["b"] == target[x]
        for index,phase in STAGES.items():
            pos = relevant & (a["phase"] == index)
            for field, event in observations_by_key.items():
                crossings[k][phase][field] += np.bincount(x[pos & event],minlength=m)


def measure(prior, steps, previous):
    root = Path(prior["folder"])
    start,end = prior["start"], prior["cycle"]
    e = load_checkpoint(root/f"state_{start}")
    c = e.config
    if not (e.cycle==start and c.population==prior["population"] and c.goods==30 and
            c.active_acquaintances==c.acquaintances==100 and prior["first"]==end-49
            and len(steps)==end-start):
        raise ValueError("Incomplete trajectory or unmatched supplier configuration")
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    count, stats, examples = 0, [], {}
    stream = hashlib.sha256()
    while e.cycle<end:
        if e.cycle == end-50:
            leaders = pick(e.state)
            control = tables(leaders,c.goods)
            counts = {k:{p:{field+suffix:np.zeros(c.goods,dtype=int) for field in KEYS
                            for suffix in ("","_turns")} for p in STAGES.values()} for k in leaders}
            crossings = {k:{p:{field:np.zeros(c.goods,dtype=int) for field in FIELDS}
                            for p in STAGES.values()} for k in leaders}
        if e.cycle>=end-50:
            pre = {k:getattr(e.state,k).copy() for k in OPENING}
            put(e,leaders)
            for key in ("_shelf_first","_shelf_last","_shelf_opening","_shelf_costs","_shelf_friction"):
                if hasattr(e,key):
                    delattr(e,key)
        payload = _metrics_payload(e.step(),e)
        t = as_trades(e)
        entry = signature(payload,decision_hashes(e,t))
        del e._price_attempts
        if not (hashlib.sha256(entry).hexdigest()==steps[e.cycle-start-1] and
                len(t)==payload["accepted_trade_count"] and check_live(e) and
                e._native_basket_execution["rayon_workers"]==8):
            raise ValueError(f"Different serial history on {e.cycle}")
        stream.update(entry)
        if e.cycle>=end-49:
            stats.append(observe(e,t,pre,control,leaders,examples))
            record(e,leaders,counts)
            record_transition(e,t,leaders,crossings)
            count += len(t)
    stop = root/f"state_{end}"
    if not stop.is_dir():
        stop = root
    check_state(e,stop)
    if (stream.hexdigest()!=prior["decisions"] or count!=prior["trades"]
            or digest(stop/"checkpoint_latest.npz")!=prior["verified"]
            or digest(root/f"state_{start}"/"checkpoint_latest.npz")!=prior["checkpoint"]
            or prior["results"]!=finish(control,stats,leaders) or prior["examples"]!=examples):
        raise ValueError("Reference decisions or baseline shelf results changed")
    result = {}
    for name,ids in leaders.items():
        lines = []
        for g,agent in enumerate(ids):
            row = dict(good=g, agent=int(agent))
            for stage,data in crossings[name].items():
                friction = {k:int(a[g]) for k,a in counts[name][stage].items()}
                if previous[name][g][stage] != friction:
                    raise ValueError("Changed original friction analysis")
                row[stage] = {field:int(a[g]) for field,a in data.items()}
                if (friction["available"]!=row[stage]["still_wanted"]
                        or friction["net_y"]!=row[stage]["last_y_waiver"]):
                    raise ValueError("Different opportunities")
                validate_counts(row[stage])
            lines.append(row)
        result[name] = lines
    return result


def run(demand, focus, reference, friction, output):
    output.mkdir(exist_ok=True,parents=True)
    inputs = sorted(demand.glob("*.json"))
    if not inputs:
        raise ValueError("No shelf observations")
    for file in inputs:
        prior = json.loads(file.read_bytes())
        baseline = focus/file.name
        original = json.loads(baseline.read_bytes())
        verify_focus(prior,original)
        path = reference/file.name
        control = json.loads(path.read_bytes())
        verify_reference(control,original,digest(baseline))
        labels = sources()
        held = friction/file.name
        previous = json.loads(held.read_bytes())
        if (prior["focus"]!=digest(baseline) or prior["reference"]!=digest(path)
                or prior["script"]!=labels["price_supplier_demand.py"]
                or prior["patch"]!=labels["price_shelf_check.patch"]
                or prior["dependency"]!=labels["price_supplier_focus.py"]
                or previous["inputs"]["demand"]!=digest(file)
                or previous["inputs"]["methods"]!=labels):
            raise ValueError("Incompatible input")
        record = dict(demand=digest(file), friction=digest(held),
                      native=digest(native_binary_path()), methods=labels,
                      script=digest(Path(__file__)),
                      patch=digest(Path(__file__).with_suffix(".patch")))
        target = output/file.name
        if target.exists():
            existing = json.loads(target.read_bytes())
            if existing["inputs"]!=record:
                raise ValueError("Mismatched measurement")
            print(file.name,"already measured",flush=True)
            continue
        result = measure(prior,control["steps"],previous["results"])
        _atomic_write_json(target,dict(inputs=record,results=result))
        print(file.name,"verified",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("demand","focus","reference","friction"):
        p.add_argument("--"+key,type=Path,default=Path("experiment_results/price_supplier_"+key)
                       if key!="friction" else Path("experiment_results/price_shelf_friction"))
    p.add_argument("--out",required=True,type=Path)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.demand,args.focus,args.reference,args.friction,args.out)
