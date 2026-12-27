"""Identify the binding gate when a producer had goods and an acquaintance still wanted them."""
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
from scripts.price_supplier_demand import (STAGES, OPENING, pick, put, tables, observe, finish, validate,
                                            signature, verify_reference, verify_focus)
from scripts.run_price_trials import decision_hashes

FIELDS = ("price", "open", "incoming", "outgoing", "both", "actual_margin")
REASONS = ("no_payment", "no_room", "no_overlap", "refused", "small",
           "both_needed", "x_only", "y_only", "either", "leg_only", "actual")
KEYS = (*REASONS,"wanted","available","net_x","net_y","net_both","strict_cost",
        "late","price_open","actual_margin","price_limited_by_friction")


def classify(d, extra):
    """Exclusive alternatives per agent, partner, product, stage, cycle. Not sums of offers."""
    n=len(d["x"])
    if extra.size!=n*len(FIELDS) or not np.isin(extra,[0,1]).all():
        raise ValueError("Invalid shadow results")
    price, ready, x, y, both, margin = extra.reshape(n,len(FIELDS)).astype(bool).T
    available=d["wants"] & ~d["out"]
    if (np.any(price & ~(available & d["joint"])) or np.any(ready & ~price)
            or np.any((x|y|both|margin) & ~ready) or np.any(margin & ~d["margin"])):
        raise ValueError("Inconsistent admissibility and price checks")
    late = d["attempts"]>=d["maximum"]
    actual = (d["existing"]>0) & ~late
    if np.any(actual & ~margin):
        raise ValueError("Positive transaction without surplus")
    possible=ready & ~late & ~actual
    # In some minimum-quantity cases changing both legs can change the
    # feasible ratio enough that only a single waiver works. Do not assume nesting.
    active = available & ~late
    events = dict(no_payment=active & ~d["pay"],
                  no_room=active & d["pay"] & ~d["joint"],
                  no_overlap=active & d["joint"] & ~price,
                  refused=price & ~ready & ~late, small=possible & ~(x|y|both),
                  both_needed=possible & both & ~(x|y),
                  x_only=possible & both & x & ~y,
                  y_only=possible & both & y & ~x,
                  either=possible & both & x & y,
                  leg_only=possible & ~both & (x|y), actual=actual)
    np.testing.assert_array_equal(sum(v.astype(int) for v in events.values()),
                                  (available & ~late).astype(int))
    events.update(wanted=d["wants"],available=available,net_x=possible & x,
                  net_y=possible & y,net_both=possible & both,
                  strict_cost=possible & both & ~margin,late=late & available,
                  price_open=ready,actual_margin=margin,
                  price_limited_by_friction=active & ~d["margin"] & price)
    return events


def record(e,leaders,counts):
    n,m=e.config.population,e.config.goods
    d=validate(e._shelf_rows,e._shelf_selection,e._shelf_spare.reshape(n,m),
               e._shelf_idle.reshape(n,m),None)
    events=classify(d,e._shelf_friction)
    for k,target in leaders.items():
        relevant=d["b"]==target[d["x"]]
        for index,phase in STAGES.items():
            pos=relevant & (d["phase"]==index)
            table=counts[k][phase]
            for field in KEYS:
                frequency=np.bincount(d["x"][pos & events[field]],minlength=m)
                table[field]+=frequency
                table[field+"_turns"]+=frequency>0


def measure(prior, steps):
    root=Path(prior["folder"])
    start,end=prior["start"],prior["cycle"]
    e=load_checkpoint(root/f"state_{start}")
    c=e.config
    if not (e.cycle==start and c.population==prior["population"] and c.goods==30 and
            c.active_acquaintances==c.acquaintances==100 and prior["first"]==end-49):
        raise ValueError("Unmatched supplier configuration")
    if len(steps)!=end-start:
        raise ValueError("Incomplete trajectory")
    e._inventory_choice_stride=1_000_000
    e._trace_price_attempts=True
    count=0
    stats=[]
    examples={}
    stream=hashlib.sha256()
    while e.cycle<end:
        if e.cycle==end-50:
            leaders=pick(e.state)
            control=tables(leaders,c.goods)
            counts={k:{p:{field+suffix:np.zeros(c.goods,dtype=int) for field in KEYS
                           for suffix in ("","_turns")} for p in STAGES.values()} for k in leaders}
        if e.cycle>=end-50:
            pre={k:getattr(e.state,k).copy() for k in OPENING}
            put(e,leaders)
            if hasattr(e,"_shelf_friction"):
                del e._shelf_friction
        payload=_metrics_payload(e.step(),e)
        t=as_trades(e)
        entry=signature(payload,decision_hashes(e,t))
        del e._price_attempts
        if not (hashlib.sha256(entry).hexdigest()==steps[e.cycle-start-1] and
                len(t)==payload["accepted_trade_count"] and check_live(e) and
                e._native_basket_execution["rayon_workers"]==8):
            raise ValueError(f"Different serial history on {e.cycle}")
        stream.update(entry)
        if e.cycle>=end-49:
            stats.append(observe(e,t,pre,control,leaders,examples))
            record(e,leaders,counts)
            count+=len(t)
    stop=root/f"state_{end}"
    if not stop.is_dir():
        stop=root
    check_state(e,stop)
    if (stream.hexdigest()!=prior["decisions"] or count!=prior["trades"]
            or digest(stop/"checkpoint_latest.npz")!=prior["verified"]
            or digest(root/f"state_{start}"/"checkpoint_latest.npz")!=prior["checkpoint"]
            or prior["results"]!=finish(control,stats,leaders) or prior["examples"]!=examples):
        raise ValueError("Reference decisions or baseline shelf results changed")
    result={}
    for name,ids in leaders.items():
        lines=[]
        for g,agent in enumerate(ids):
            row=dict(good=g,agent=int(agent))
            for stage,data in counts[name].items():
                row[stage]={field:int(a[g]) for field,a in data.items()}
                previous=prior["results"][name][g][stage]
                if (previous["stocked"]!=row[stage]["available"] or
                        previous["wants"]!=row[stage]["wanted"]):
                    raise ValueError("Different opportunities")
            lines.append(row)
        result[name]=lines
    return result


def sources():
    return {f:digest(Path(__file__).with_name(f)) for f in (
            "price_shelf_check.patch","price_shelf_friction.patch","price_supplier_demand.py",
            "price_shelf_friction.py","price_supplier_focus.py")}


def run(demand, focus, reference, output):
    output.mkdir(exist_ok=True,parents=True)
    inputs=sorted(demand.glob("*.json"))
    if not inputs:
        raise ValueError("No shelf observations")
    for file in inputs:
        prior=json.loads(file.read_bytes())
        baseline=focus/file.name
        original=json.loads(baseline.read_bytes())
        verify_focus(prior,original)
        path=reference/file.name
        control=json.loads(path.read_bytes())
        verify_reference(control,original,digest(baseline))
        labels=sources()
        if (prior["focus"]!=digest(baseline) or prior["reference"]!=digest(path)
                or prior["script"]!=labels["price_supplier_demand.py"]
                or prior["patch"]!=labels["price_shelf_check.patch"]
                or prior["dependency"]!=labels["price_supplier_focus.py"]):
            raise ValueError("Incompatible input")
        record=dict(demand=digest(file),native=digest(native_binary_path()),methods=labels)
        target=output/file.name
        if target.exists():
            existing=json.loads(target.read_bytes())
            if existing["inputs"]!=record:
                raise ValueError("Mismatched measurement")
            print(file.name,"already measured",flush=True)
            continue
        result=measure(prior,control["steps"])
        _atomic_write_json(target,dict(inputs=record,results=result))
        print(file.name,"verified",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("demand","focus","reference","out"):
        p.add_argument("--"+key,required=True,type=Path)
    args=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.demand,args.focus,args.reference,args.out)
