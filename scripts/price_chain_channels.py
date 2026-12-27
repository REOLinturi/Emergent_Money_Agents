"""Sensitivity check: separate the onward channel from a collector's direct retail business."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live
from scripts.mature_capture import as_trades,check_state
from scripts.observe_price_chains import history, links
from scripts.price_chain_events import events, PATH, POLICIES, UNKNOWN, RETURN, LONG, PAYMENT, route_records
from scripts.price_chain_routes import stages, identify, batches, coincidence, CUTS, mass
from scripts.price_collection import availability, collection_detail, delivery_costs, handling, opening_links
from scripts.run_price_trials import decision_hashes


def onward(rows, n,contacts,meetings,opening=None):
    """For each origin and destination compare number of reached households with effective reach."""
    length = rows["length"].astype(int)
    valid = (rows["flags"]&(UNKNOWN|RETURN|LONG))==0
    known = valid&(length>=2)
    q = rows["qty"]
    r = rows["route"]
    first = r[known,0].astype(int)
    last = r[known,length[known]-1].astype(int)
    people,back = np.unique(first*n+last,return_inverse=True)
    by_pair = np.bincount(back,weights=q[known])
    producer,consumer = np.divmod(people,n)
    reached = np.bincount(producer,minlength=n)
    weight = np.bincount(producer,weights=by_pair,minlength=n)
    squares = np.bincount(producer,weights=by_pair**2,minlength=n)
    effective = weight**2/np.maximum(squares,1.e-300)
    # A mere trace is not the same as a material part of a person's consumption.
    demand = np.bincount(consumer,weights=by_pair,minlength=n)
    substantial = np.bincount(producer[by_pair>=.1*demand[consumer]],minlength=n)
    high = int(weight.argmax())
    distant = ~(contacts[producer,consumer]|contacts[consumer,producer]|
                meetings[producer,consumer]|meetings[consumer,producer])
    far = np.bincount(producer,weights=distant*by_pair,minlength=n)
    spread = dict(id=high,share=float(weight[high]),reached=int(reached[high]),
                  substantial=int(substantial[high]),effective=float(effective[high]),
                  far=float(far[high]),best_effective=float(effective.max()),
                  above100=int((effective>100.).sum()),max_substantial=int(substantial.max()))
    local = availability(rows[known],n,opening) if opening is not None else None
    costs = delivery_costs(rows[known]) if "retained" in rows.dtype.names else None
    take = valid&(length>=4)
    rows = rows[take]
    r = rows["route"]
    qty = rows["qty"]
    length = length[take]
    result = dict(observed=float(weight.sum()),via_two=float(route_records(rows)["qty"].sum()),reach=spread,
                  above100=float(weight[effective>100.].sum()))
    if local is not None:
        result["local"] = local
    s = stages(r,length,qty,n)
    s["w"] = qty
    paid = (rows["flags"]&PAYMENT)!=0
    merged,split = batches(rows,r,length-1,qty,n)
    if costs is not None:
        result["costs"] = {**costs,**handling(rows,merged)}
    for code,cut in CUTS.items():
        roles,flags = identify(r,length,s,cut,n)
        name = "collection" if code=="strict" else "relaxed"
        result[name] = collection_detail(rows,n,roles["collector"],merged,split,cut[0],cut[2])
        result[code] = dict(**mass(flags,qty),**coincidence(length-1,paid,qty,flags),
             collectors=int(roles["collector"].sum()),distributors=int(roles["distributor"].sum()),
             forward_mixed=float(qty[merged&flags["collector"]].sum()),
             full_no_payment=float(qty[flags["full"]&~paid].sum()),
             full_batches=float(qty[flags["full"]&merged&split].sum()),
             ends_no_payment=float(qty[flags["converge_diverge"]&~paid].sum()))
    return result


def accounts(document,parsed,totals):
    # Charges are on physical units net of delivery. Both bounds are relaxations;
    # neither assumes a particular order for fungible stocks.
    floors = np.array(document["threshold"])
    floors[1] = np.maximum(floors[1],document["source"])
    checks = np.asarray(document["consumed"])
    np.testing.assert_allclose(checks,totals["received"],rtol=2.e-9,atol=1.e-6)
    if (np.diff(floors,axis=0)>1.e-5).any():
        raise ValueError("Nonmonotone relay bound")
    for x in parsed:
        if np.any(floors > np.asarray(x)+1.e-5+checks*1.e-9):
            raise ValueError("Overclaimed a mandatory path")
    total = checks+totals["own"]
    return dict(raw=document,all=total.tolist(),forced=floors.tolist(),
              shares=(floors.sum(axis=1)/total.sum()).tolist(),
              actual=[(np.asarray(x).sum(axis=1)/total.sum()).tolist() for x in parsed])


def sample(folder,start,warm,size,tmp,ledger,exe,original):
    point = folder/f"state_{start}"
    first,begin,end = start+1,start+warm+1,start+warm+size
    e = load_checkpoint(point)
    n,m = e.state.stock.shape
    if e.cycle!=start or e.config.active_acquaintances!=e.config.acquaintances or size<1 or warm<0:
        raise ValueError("Unexpected setup")
    ref = history(folder,first,end)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    contacts = np.zeros((n,n),dtype=bool)
    meetings = np.zeros_like(contacts)
    links(e.state.friend_id,contacts)
    opening = opening_links(e.state.friend_id)
    report = dict(source=folder.as_posix(),dimensions=[n,m,e.config.acquaintances],start=start,begin=begin,
                  end=end,native=digest(native_binary_path()),checkpoint=digest(point/"checkpoint_latest.npz"),
                  binaries=[digest(ledger),digest(exe)],scripts={f:digest(Path(__file__).with_name(f))
                              for f in ("price_chain_channels.py","price_collection.py","price_chain_bounds.rs","price_chain_events.py",
                                        "price_chain_routes.py","price_chain_ledger.rs")})
    data = {"own":np.zeros(m),"received":np.zeros(m)}
    count = 0
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        path = Path(d)/"events"
        with path.open("wb") as stream:
            stream.write(struct.pack("<4s5I",b"DCH2",n,m,first,begin,end))
            while e.cycle<end:
                before,speed = e.state.stock.copy(),e.state.efficiency.copy()
                payload = _metrics_payload(e.step(),e)
                trades = as_trades(e)
                met,decisions = ref[e.cycle]
                hashed = decision_hashes(e,trades)
                del e._price_attempts
                if (met!=payload or any(decisions[k]!=v for k,v in hashed.items())
                        or len(trades)!=payload["accepted_trade_count"] or not check_live(e)
                        or e._native_basket_execution["rayon_workers"]!=8):
                    raise ValueError(f"Different decisions at {e.cycle}")
                links(e.state.friend_id,contacts)
                meetings[trades["actor"],trades["peer"]] = True
                count += len(trades)
                rows,stats = events(e.config,before,speed,e.state,trades,e.cycle==first)
                stream.write(struct.pack("<II",e.cycle,len(rows)))
                stream.write(rows.tobytes())
                stream.write(e.state.stock.astype("<f8",copy=False).tobytes())
                if e.cycle>=begin:
                    for k in data:
                        data[k] += stats[k]
        if (folder/f"state_{end}"/"checkpoint_latest.json").exists():
            check_state(e,folder/f"state_{end}")
            report["end_state"] = "matched"
        report["trades"] = count
        paths = [Path(d)/k for k in POLICIES]
        with path.open("rb") as stream:
            bounds = json.loads(subprocess.check_output([exe.resolve()],stdin=stream))
        with path.open("rb") as stream:
            audit = [json.loads(x) for x in subprocess.check_output([ledger.resolve(),*paths],stdin=stream).splitlines()]
        parsed = []
        prior = json.loads(original.read_bytes()) if original else None
        for label,p,book in zip(POLICIES,paths,audit,strict=True):
            z = np.fromfile(p,dtype=PATH)
            if book["lifo"]!=(label=="lifo") or z.nbytes!=p.stat().st_size:
                raise ValueError("Invalid trace")
            if prior and (book!=prior[label]["balances"] or count!=prior["settled"]):
                raise ValueError("Inconsistent original replay")
            by_good = z["good"]
            route = z["length"]
            volumes = np.stack([np.bincount(by_good[route>j],weights=z["qty"][route>j],minlength=m)
                                for j in range(1,5)])
            parsed.append(volumes)
            order = np.argsort(by_good,kind="stable")
            offsets = np.searchsorted(by_good,np.arange(m+1),sorter=order)
            report[label] = []
            for g in range(m):
                row = onward(z[order[offsets[g]:offsets[g+1]]],n,contacts,meetings,opening)
                if prior:
                    old = prior[label]["all"][g]
                    np.testing.assert_allclose([row["observed"],row["via_two"]],
                                              [old["traced"],old["two"]+old["three_plus"]],rtol=1.e-9)
                report[label].append(row)
            del z
        report["bounds"] = accounts(bounds,parsed,data)
        report["reference"] = digest(original) if original else None
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs="+",required=True)
    p.add_argument("--starts",nargs="+",type=int,required=True)
    p.add_argument("--warm",type=int,default=20)
    p.add_argument("--size",type=int,default=20)
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--ref",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    _worker_setup(8)
    with AwakeGuard():
        for folder in args.folders:
            for start in args.starts:
                key = f"{folder.name}_{start}_{args.warm}_{args.size}.json"
                report = sample(folder,start,args.warm,args.size,args.tmp,
                              args.tmp/"price_chain.exe",args.tmp/"price_bound.exe",args.ref/key if args.ref else None)
                out = args.out/key
                if out.exists():
                    if json.loads(out.read_bytes())!=report:
                        raise ValueError(f"Different report already at {out}")
                else:
                    _atomic_write_json(out,report)
                print(key,report["bounds"]["shares"],flush=True)
