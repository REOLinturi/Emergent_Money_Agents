"""Reproduce a bounded history before reconstructing physical distribution chains."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live
from scripts.mature_capture import as_trades, check_state
from scripts.price_chain_events import Recorder, POLICIES, route_records
from scripts.price_chain_routes import good_routes, TASKS
from scripts.price_network_accounts import account
from scripts.price_network_stats import ranks, tails
from scripts.run_price_network import verify
from scripts.run_price_trials import decision_hashes


def history(folder, first, last):
    if (folder/"verified.json").exists():
        rows = verify(folder.parent,folder.name,last)
        return {k:rows[k] for k in range(first,last+1)}
    if (folder/"complete.json").exists():
        info = json.loads((folder/"complete.json").read_bytes())
        if (info["manifest"]["native"]!=digest(native_binary_path()) or
                info["cycles"]<last or info["manifest"].get("reverse")):
            raise ValueError("Wrong binary or history")
        rows = {}
        for step,files in info["blocks"].items():
            if int(step)<first or int(step)>last+24:
                continue
            journal = folder/f"rows_{step}.json"
            if digest(journal)!=files[journal.name]:
                raise ValueError("Modified trajectory")
            for row in json.loads(journal.read_bytes()):
                if first<=row["cycle"]<=last:
                    rows[row["cycle"]] = (row["metrics"],row["decisions"])
        if set(rows)!=set(range(first,last+1)):
            raise ValueError("Incomplete trajectory")
        return rows
    raise ValueError("No verifiable decision trace")


def links(friend_ids, observed):
    i,j = np.nonzero(friend_ids>=0)
    observed[i,friend_ids[i,j]] = True


def career(masks,panels,individual):
    """Lag roles by consumption time. People can do several jobs; counts are not additive."""
    groups = {k:v.sum(axis=0) for k,v in masks.items()}
    active = np.logical_or.reduce([v>0 for v in groups.values()])
    groups.update(any=active.astype(int),none=(~active).astype(int))
    record = {}
    for key,count in groups.items():
        subset = count>0
        row = dict(n=int(subset.sum()),positions=int(count.sum()))
        if row["n"]:
            for name,array in panels.items():
                lo,hi = np.split(array,2)
                for suffix,y in (("early",lo.mean(axis=0)),("later",hi.mean(axis=0))):
                    z = y[subset]
                    row[name+"_"+suffix] = dict(mean=float(z.mean()),median=float(np.median(z)),
                                                   rank=float(ranks(y)[subset].mean()),
                                                   top=float(tails(-y)[subset].mean()))
            leftover = {}
            for k,v in individual.items():
                leftover[k] = float(v[subset].mean())
            row["previous_network"] = leftover
        record[key] = row
    return record


def trade_mix(a,b,count,n):
    """Direct economic ties among all agents, not inferred shipment routes."""
    i,j = np.minimum(a,b).astype(np.int64),np.maximum(a,b).astype(np.int64)
    keys,index = np.unique(i*n+j,return_inverse=True)
    wt = np.bincount(index,weights=count)
    who = np.concatenate((keys//n,keys%n))
    both = np.tile(wt,2)
    total = np.bincount(who,weights=both,minlength=n)
    squared = np.bincount(who,weights=both**2,minlength=n)
    return dict(partners=np.bincount(who,minlength=n),trades=total,
                effective=total**2/np.maximum(squared,1.))


def classify(rows,begin,end,totals,n,contacts,meetings,m,panels=None,network=None):
    middle = begin+(end-begin+1)//2-1
    half = rows["tick"]<=middle
    own = totals["own"]
    parts = {"all": [],"early": [],"late": []}
    masks = {k:np.zeros((m,n),bool) for k in TASKS}
    by_good = rows["good"]
    if np.any(by_good>=m) or np.any((rows["tick"]<begin)|(rows["tick"]>end)):
        raise ValueError("Invalid sample")
    index = np.argsort(by_good,kind="stable")
    offsets = np.searchsorted(by_good,np.arange(m+1),sorter=index)
    size = middle-begin+1
    for g in range(m):
        here = index[offsets[g]:offsets[g+1]]
        lots = rows[here]
        a = half[here]
        group = (n,contacts,meetings)
        entire,_ = good_routes(lots,*group,own[:,g].sum())
        earlier,prior = good_routes(lots[a],*group,own[:size,g].sum(),save=True)
        later,_ = good_routes(lots[~a],*group,own[size:,g].sum(),previous=prior)
        for label in TASKS:
            masks[label][g] = prior["strict"]["roles"][label]
        fresh = lots[(~a)&(lots["birth"]>middle)]
        latter,_ = good_routes(fresh,*group,0.,previous=prior)
        later["strict"].update(fresh_volume=latter["traced"],fresh_ends=latter["strict"]["prior_ends"],
                              fresh_full=latter["strict"]["prior_full"])
        for part,res in zip(parts,(entire,earlier,later),strict=True):
            parts[part].append(dict(good=g,**res))
        np.testing.assert_allclose(entire["total"],earlier["total"]+later["total"],rtol=2e-10)
    if panels is not None:
        parts["career"] = career(masks,panels,network)
    return parts


def replay(exe, folder, start, warm, size, temp, observer=None):
    first,sample,end = start+1,start+warm+1,start+warm+size
    if start<1 or warm<0 or size<2 or size%2:
        raise ValueError("Need a start state and two equal observation halves")
    point = folder/f"state_{start}"
    e = load_checkpoint(point)
    cfg = e.config
    n,m = cfg.population,cfg.goods
    if e.cycle!=start or cfg.active_acquaintances!=cfg.acquaintances:
        raise ValueError("Wrong period or incomplete local search")
    reference = history(folder,first,end)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    contacts = np.zeros((n,n),dtype=bool)
    meetings = np.zeros_like(contacts)
    links(e.state.friend_id,contacts)
    if observer is not None:
        observer.before(e.state.friend_id)
    report = dict(source=folder.as_posix(),dimensions=[n,m,cfg.acquaintances],
                  first=first,sample=sample,end=end,settled=0,proposed=0,matched_cycles=0,
                  checkpoint=digest(point/"checkpoint_latest.npz"),
                  binary=digest(native_binary_path()),ledger=digest(exe),
                  scripts={f:digest(Path(__file__).with_name(f)) for f in (
                      "observe_price_chains.py","price_chain_events.py","price_chain_routes.py",
                      "price_chain_ledger.rs","price_material_audit.py")})
    trajectory = hashlib.sha256()
    activity,trade_pairs = [],[]
    people = {k:[] for k in ("living","fixed","income","production","assets","volume","skill")}
    with tempfile.TemporaryDirectory(dir=temp) as stage:
        stream = Recorder(exe,stage,e.state.stock,first,sample,end,
                          archive=observer.archive if observer is not None else None)
        try:
            while e.cycle<end:
                before = e.state.stock.copy()
                efficiency = e.state.efficiency.copy()
                payload = _metrics_payload(e.step(),e)
                t = as_trades(e)
                metrics,decisions = reference[e.cycle]
                hashed = decision_hashes(e,t)
                del e._price_attempts
                if (metrics!=payload or any(decisions[k]!=v for k,v in hashed.items())
                        or len(t)!=payload["accepted_trade_count"] or not check_live(e)
                        or e._native_basket_execution["rayon_workers"]!=8):
                    raise ValueError(f"Different trajectory or worker count in cycle {e.cycle}")
                trajectory.update(json.dumps([metrics,hashed],sort_keys=True,allow_nan=False).encode())
                report["settled"] += len(t)
                report["proposed"] += payload["proposed_trade_count"]
                report["matched_cycles"] += 1
                links(e.state.friend_id,contacts)
                meetings[t["actor"],t["peer"]] = True
                stream.append(e,before,efficiency,t)
                if e.cycle>=sample:
                    a = e.state.produced_this_period.astype(float)
                    effective = (a.sum(axis=0)**2)/np.maximum((a*a).sum(axis=0),1e-20)
                    top = a.max(axis=0)/np.maximum(a.sum(axis=0),1e-20)
                    activity.append(np.stack([a.sum(axis=0),(a>0).sum(axis=0),effective,top]))
                    outcomes,checks = account(cfg,e.state,before,t)
                    for key in people:
                        people[key].append(outcomes[key])
                    if e.cycle<sample+size//2:
                        trade_pairs.append((t["actor"].copy(),t["peer"].copy()))
            books,totals = stream.close()
        except BaseException:
            stream.abort()
            raise
        report.update(verification=trajectory.hexdigest(),own=totals["own"].sum(axis=0).tolist(),
                     consumed_from_stock=totals["stock"].sum(axis=0).tolist(),
                     direct_use=totals["direct"].sum(axis=0).tolist(),
                     output=dict(zip(("quantity","count","effective","top"),
                                     np.mean(activity,axis=0).tolist(),strict=True)))
        if (folder/f"state_{end}"/"checkpoint_latest.json").exists():
            check_state(e,folder/f"state_{end}")
            report["end_state"] = "matched"
        elif (folder/"verified.json").exists() and end==json.loads((folder/"verified.json").read_bytes())["cycles"]:
            check_state(e,folder)
            report["end_state"] = "matched"
        aa,bb = [np.concatenate(v) for v in zip(*trade_pairs)]
        network = trade_mix(aa,bb,np.ones(len(aa)),n)
        panels = {k:np.stack(v) for k,v in people.items()}
        if observer is not None:
            observer.stratify(panels,network,sample+size//2-1)
        for name,log,book in zip(POLICIES,stream.paths,books,strict=True):
            rows = np.fromfile(log,dtype=stream.layout)
            if rows.nbytes!=log.stat().st_size:
                raise ValueError("Partial parcel")
            by_good = np.bincount(rows["good"],weights=rows["qty"],minlength=m)
            np.testing.assert_allclose(by_good,totals["received"].sum(axis=0),rtol=2e-9,atol=1e-6)
            parts = classify(route_records(rows),sample,end,totals,n,contacts,meetings,m,panels,network)
            report[name] = dict(parcels=len(rows),balances=book,**parts)
            if observer is not None:
                observer.consume(name,rows,totals,contacts,meetings,parts["all"])
            del rows
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",nargs="+",type=Path,required=True)
    p.add_argument("--starts",nargs="+",type=int,required=True)
    p.add_argument("--warm",type=int,default=20)
    p.add_argument("--size",type=int,default=20)
    p.add_argument("--exe",type=Path,default=Path("tmp/price_chain.exe"))
    p.add_argument("--work",type=Path,default=Path("tmp"))
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    _worker_setup(8)
    with AwakeGuard():
        for d in args.folders:
            for start in args.starts:
                report = replay(args.exe,d,start,args.warm,args.size,args.work)
                path = args.out/f"{d.name}_{start}_{args.warm}_{args.size}.json"
                if path.exists():
                    if json.loads(path.read_bytes())!=report:
                        raise ValueError(f"Different evidence already at {path}")
                else:
                    _atomic_write_json(path,report)
                print(d.name,start,report["end"],report["settled"],report["fifo"]["parcels"],flush=True)
