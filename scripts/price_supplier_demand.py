"""Shadow quotes after the last payment, never a simulation with extra inventory.

For a fixed supplier inspect only actors later in the same round. A witness is
one extra transaction, not a simultaneous plan. In particular no sum of all
potential quantities is interpreted as realizable output.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint, _metrics_payload, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live
from scripts.mature_capture import as_trades, check_state
from scripts.observe_price_chains import history
from scripts.price_supplier_focus import (OPENING, CATEGORIES, opening_turn, choose, verify_made)
from scripts.run_price_trials import decision_hashes

FIELDS = ("a b x phase target stock gate wants out pay joint margin upper spare "
          "feasible spare_only existing blocked relaxed attempts maximum").split()
STAGES = {1:"inventory",2:"consumption"}
EVENTS = ("visits wants out stocked willing joint margin room possible conservative "
          "relaxed existing blocked exhausted").split()
FLAGS = ("wants","out","pay","joint","margin")
INDEX = ("a","b","x","phase","attempts","maximum")


def validate(raw, choices, spare, idle, agents):
    if raw.ndim!=1 or raw.size%len(FIELDS):
        raise ValueError("Incomplete quote record")
    a = raw.reshape(-1,len(FIELDS))
    if not np.isfinite(a).all() or np.any(a<0):
        raise ValueError("Invalid quote inputs")
    d = dict(zip(FIELDS,a.T,strict=True))
    for k in INDEX:
        if np.any(d[k].astype(int)!=d[k]):
            raise ValueError("Non-integer identity")
        d[k] = d[k].astype(int)
    for k in FLAGS:
        if not np.isin(d[k],[0,1]).all():
            raise ValueError("Not a gate")
        d[k] = d[k].astype(bool)
    n,m=choices.shape
    if (np.any(d["a"]>=n) or np.any(d["b"]>=d["a"]) or np.any(d["x"]>=m)
            or np.any(~choices[d["b"],d["x"]]) or not np.isin(d["phase"],list(STAGES)).all()
            or np.any(d["attempts"]>d["maximum"]) or np.any(d["maximum"]<=0)):
        raise ValueError("Unexpected partner, good or period")
    code = (((d["a"]*n+d["b"])*m+d["x"])*3+d["phase"])
    if len(np.unique(code))!=len(code):
        raise ValueError("Repeated quote")
    if any(not np.array_equal(d[key],values[d["b"],d["x"]])
           for key,values in (("upper",spare),("spare",idle))):
        raise ValueError("Different shelf amounts from the same production")
    if (not np.array_equal(d["out"],d["stock"]<=d["gate"])
            or np.any(d["pay"]&~d["wants"]) or np.any(d["joint"]&~d["pay"])
            or np.any(d["margin"]&~d["joint"]) or np.any(d["spare"]>d["upper"])
            or np.any(d["spare_only"]>d["feasible"]) or np.any(d["feasible"]>d["relaxed"])):
        raise ValueError("Inconsistent quote statuses")
    potential=d["relaxed"]>0
    known=(d["blocked"]>0)|(d["existing"]>0)
    if (np.any(potential & ~(d["wants"] & d["out"] & d["margin"] & (d["upper"]>0)))
            or np.any(known & ~(d["wants"] & ~d["out"] & d["margin"]))
            or np.any((d["spare_only"]>0)&(d["spare"]<=0))
            or np.any((d["feasible"]>0)&(d["attempts"]>=d["maximum"]))):
        raise ValueError("No matching opportunity")
    if agents is not None:
        # Agents' outgoing contact list cannot change between their own phases:
        # new random nominations add the actor to someone else's list.
        for phase in STAGES:
            keep = d["phase"]==phase
            keys = np.sort((code[keep]-phase)//3)
            np.testing.assert_array_equal(keys,agents,err_msg="Missing contact or product")
    return d


def expected_rows(choices, contacts):
    """IDs as of the consumption turn recorded independently, to check coverage of the trace."""
    n,m=choices.shape
    a,col=np.nonzero((contacts>=0)&(contacts<np.arange(n)[:,None]))
    b=contacts[a,col].astype(int)
    keep=choices.any(axis=1)[b]
    a,b=a[keep],b[keep]
    j,x=np.nonzero(choices[b])
    return np.sort((a[j]*n+b[j])*m+x)


def gates(d):
    w = d["wants"]
    out = w & d["out"]
    return dict(visits=np.ones(len(w),bool),wants=w,out=out,stocked=w&~out,
                willing=out & d["pay"],joint=out & d["joint"],margin=out & d["margin"],
                room=out & d["margin"] & (d["upper"]>0),
                possible=d["feasible"]>0,conservative=d["spare_only"]>0,
                relaxed=d["relaxed"]>0,existing=d["existing"]>0,blocked=d["blocked"]>0,
                exhausted=w & (d["attempts"]>=d["maximum"]))


def add_counts(table, d, leaders, g, cycle, records):
    masks = gates(d)
    for name,picks in leaders.items():
        chosen = d["b"]==picks[d["x"]]
        for phase,stage in STAGES.items():
            dest=table[name][stage]
            ok=chosen & (d["phase"]==phase)
            for k,mask in masks.items():
                ids = d["x"][ok&mask]
                dist = np.bincount(ids,minlength=g)
                dest[k]+=dist
                dest[k+"_turns"]+=(dist>0)
            for k in ("existing","blocked","conservative","possible"):
                for r in np.flatnonzero(ok&masks[k]):
                    # One positive example per outcome/product/stage across the run.
                    key=f"{name}_{stage}_{k}_g{d['x'][r]}"
                    if key not in records:
                        records[key]=dict(cycle=cycle,**{j:v[r].item() for j,v in d.items()})


def pick(s):
    first = s.recent_production.argmax(axis=0)
    fast = s.efficiency.argmax(axis=0)
    return dict(earlier=first,fastest=fast)


def tables(leaders,g):
    return {key:{stage:{k+suffix:np.zeros(g,int) for k in EVENTS for suffix in ("","_turns")}
                 for stage in STAGES.values()} for key in leaders}


def put(engine, leaders):
    c = engine.config
    mask = np.zeros((c.population,c.goods),bool)
    for ids in leaders.values():
        mask[ids,np.arange(c.goods)] = True
    engine._shelf_selection = mask
    for name in ("_shelf_rows","_shelf_idle","_shelf_spare","_shelf_friends"):
        if hasattr(engine,name):
            delattr(engine,name)


def observe(e, trades, pre, table, leaders, examples):
    s,c = e.state,e.config
    plan = opening_turn(c,pre,s,trades)
    r = choose(c,pre,s.talent_mask,s.base_need,plan)
    verify_made(s,plan,r,c)
    mask=e._shelf_selection
    n,m=mask.shape
    spare = e._shelf_spare.reshape(n,m)
    idle = e._shelf_idle.reshape(n,m)
    if (np.any(spare<0.) or np.any(idle<0.) or np.any(idle>spare)
            or not np.isfinite(spare).all() or not np.isfinite(idle).all()
            or np.any(spare[~mask]) or np.any(idle>pre["stock_limit"].astype(float)*.1)):
        raise ValueError("Invalid training or storage limit")
    if np.any((spare>0)&(r["tag"]!=CATEGORIES.index("limited_space"))):
        raise ValueError("Extra manufacturing was not shelf limited")
    if np.any((r["exact"].astype(float)+spare)>r["cap"].astype(float)*1.000002):
        raise ValueError("Impossible time budget")
    friends=e._shelf_friends.reshape(n,c.acquaintances)
    if np.any((friends>=n)|(friends<-1)) or np.any(friends==np.arange(n)[:,None]):
        raise ValueError("Invalid contacts")
    obs=validate(e._shelf_rows,mask,spare,idle,expected_rows(mask,friends))
    add_counts(table,obs,leaders,m,e.cycle,examples)
    return {kind:np.stack([(spare>0)[ids,np.arange(m)],(idle>0)[ids,np.arange(m)]])
            for kind,ids in leaders.items()}


def finish(tables, stats, leaders):
    result={}
    for name,ids in leaders.items():
        data=np.stack([r[name] for r in stats]).sum(axis=0)
        by_good=[]
        for x,seller in enumerate(ids):
            row=dict(good=x,agent=int(seller),limited=int(data[0,x]),narrow=int(data[1,x]))
            for stage,counters in tables[name].items():
                rec={k:int(arr[x]) for k,arr in counters.items()}
                for key in EVENTS:
                    if rec[key+"_turns"]>min(len(stats),rec[key]):
                        raise ValueError("Invalid subset of seller turns")
                if rec["possible_turns"]>row["limited"] or rec["conservative_turns"]>row["narrow"]:
                    raise ValueError("Unsourced opportunity")
                row[stage]=rec
            by_good.append(row)
        result[name]=by_good
    return result


def signature(metrics, hashes):
    return json.dumps([metrics,hashes],sort_keys=True,allow_nan=False).encode()


def reference(prior):
    """Run with the original library: the archive reader verifies its exact identity."""
    if digest(native_binary_path()) != prior["native"]:
        raise ValueError("Reference export requires the original simulation binary")
    first,last = prior["start"]+1,prior["cycle"]
    source = history(Path(prior["folder"]),first,last)
    proof = dict(native=prior["native"],first=first,steps=[])
    total = hashlib.sha256()
    for i in range(first,last+1):
        metrics, decisions = source[i]
        hashes = {f"{kind}_{n}":decisions[f"{kind}_{n}"] for kind in
                  ("attempts","settlements","published") for n in range(4)}
        entry = signature(metrics,hashes)
        total.update(entry)
        proof["steps"].append(hashlib.sha256(entry).hexdigest())
    if total.hexdigest()!=prior["decisions"]:
        raise ValueError("Reference is not the supplier trajectory")
    return proof


def verify_reference(proof, prior, source):
    if (proof["native"]!=prior["native"] or proof["focus"]!=source
            or proof["first"]!=prior["start"]+1
            or len(proof["steps"])!=prior["cycle"]-prior["start"]):
        raise ValueError("Different source or reference interval")


def assess(folder,start,end,window,steps):
    point = folder/f"state_{start}"
    e=load_checkpoint(point)
    c=e.config
    if not (e.cycle==start and 1<=window<=end-start and c.basic_round_elastic
            and not c.legacy_extra_demand_round and c.experimental_consumption_rule=="baseline"
            and c.goods==30 and c.population in (3000,10000) and c.active_acquaintances==c.acquaintances==100
            and c.experimental_session_pairwise_offer_exhaustion and e.state.stock.dtype==np.float64):
        raise ValueError("Unexpected trajectory")
    e._inventory_choice_stride=1_000_000
    e._trace_price_attempts=True
    count=0
    stats=[]
    examples={}
    trajectory=hashlib.sha256()
    if len(steps)!=end-start:
        raise ValueError("Incomplete reference")
    while e.cycle<end:
        s=e.state
        if e.cycle==end-window:
            leaders=pick(s)
            tbl=tables(leaders,c.goods)
        if e.cycle>=end-window:
            pre={k:getattr(s,k).copy() for k in OPENING}
            put(e,leaders)
        payload=_metrics_payload(e.step(),e)
        t=as_trades(e)
        entry=signature(payload,decision_hashes(e,t))
        del e._price_attempts
        if not (hashlib.sha256(entry).hexdigest()==steps[e.cycle-start-1] and
                len(t)==payload["accepted_trade_count"] and check_live(e) and
                e._native_basket_execution["rayon_workers"]==8):
            raise ValueError(f"Different serial history on {e.cycle}")
        trajectory.update(entry)
        if e.cycle>end-window:
            try:
                stats.append(observe(e,t,pre,tbl,leaders,examples))
            except (ValueError, AssertionError) as err:
                raise ValueError(f"{folder} cycle {e.cycle}") from err
            count += len(t)
    stop=folder/f"state_{end}"
    if not stop.is_dir():
        stop=folder
    check_state(e,stop)
    return dict(results=finish(tbl,stats,leaders),examples=examples,start=start,first=end-window+1,
                cycle=end,trades=count,folder=folder.as_posix(),
                checkpoint=digest(point/"checkpoint_latest.npz"),decisions=trajectory.hexdigest(),
                verified=digest(stop/"checkpoint_latest.npz"),native=digest(native_binary_path()),
                population=c.population,goods=c.goods,contacts=c.active_acquaintances)


def verify_focus(proof, prior):
    for k in ("checkpoint","first","start","cycle","population","folder","verified","trades",
              "decisions","goods","contacts"):
        if prior[k]!=proof[k]:
            raise ValueError(f"Replay differs from producer history: {k}")
    for kind in proof["results"]:
        for line,base in zip(proof["results"][kind],prior["results"][kind],strict=True):
            if line["agent"]!=base["first_agent"] or line["good"]!=base["good"]:
                raise ValueError("Selection differs from supplier reference")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--focus",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-reference",action="store_true")
    mode.add_argument("--out",type=Path)
    args=p.parse_args()
    destination = args.reference if args.prepare_reference else args.out
    destination.mkdir(exist_ok=True,parents=True)
    if not any(args.focus.glob("*.json")):
        raise ValueError("Missing supplier runs")
    _worker_setup(8)
    with AwakeGuard():
        for file in sorted(args.focus.glob("*.json")):
            prior=json.loads(file.read_bytes())
            if prior["first"] not in (451,2951):
                continue
            if args.prepare_reference:
                item=reference(prior)
                item.update(focus=digest(file))
            else:
                path=args.reference/file.name
                ref=json.loads(path.read_bytes())
                verify_reference(ref,prior,digest(file))
                item=assess(Path(prior["folder"]),prior["start"],prior["cycle"],50,ref["steps"])
                verify_focus(item,prior)
                item.update(focus=digest(file),script=digest(Path(__file__)),reference=digest(path),
                            patch=digest(Path(__file__).with_name("price_shelf_check.patch")),
                            dependency=digest(Path(__file__).with_name("price_supplier_focus.py")))
            target=destination/file.name
            if target.is_file() and json.loads(target.read_bytes())!=item:
                raise ValueError(f"Existing measurements differ in {target}")
            _atomic_write_json(target,item)
            print(file.name,prior["trades"],"verified",flush=True)
