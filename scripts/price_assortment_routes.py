"""Bounded-memory physical replay for the matched 10k economies, no model changes.

Keep trades chronological. Split only already-consumed receipts within one
book, preserving their order and the physical ledger's global transfer IDs.
"""
import argparse
from contextlib import ExitStack
import hashlib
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
from scripts.continue_price_network import verified_states
from scripts.mature_capture import as_trades, check_state
from scripts.observe_price_chains import history, links, trade_mix, career
from scripts.price_chain_channels import onward, accounts
from scripts.price_chain_events import POLICIES, DETAIL, EVENT, OPEN, domestic, route_records
from scripts.price_lot_sources import Chronological, KEYS
from scripts.price_chain_people import earlier_groups, follow
from scripts.price_chain_repeats import (CHANNELS, BOUND_FIELDS, bounded_accounts, two_periods,
                                         indirect_reach, passage, overlap, witness_path, read_assembly)
from scripts.price_chain_routes import good_routes, TASKS
from scripts.price_collection import opening_links
from scripts.price_collection_joint import sales, common, select, FIRST, MID, END, START
from scripts.price_network_accounts import account
from scripts.price_supplier_routes import delivery, production, validate as verify_delivery
from scripts.run_price_trials import decision_hashes

SCRIPTS = ("observe_price_chains.py", "price_chain_events.py", "price_chain_routes.py",
           "price_material_audit.py", "price_chain_ledger.rs", "price_chain_bounds.rs",
           "price_assembly_bounds.rs", "price_chain_channels.py", "price_chain_people.py",
           "price_network_accounts.py", "price_network_stats.py", "price_collection.py",
           "price_chain_repeats.py", "price_collection_joint.py", "price_collection_proof.py",
           "price_supplier_routes.py", "price_assortment_routes.py", "price_lot_sources.py",
           "price_assortment_fills.py", "price_supplier_focus.py", "price_lot_rounding.patch")
PROGRAMS = ("price_chain.exe", "price_bound.exe", "price_assembly.exe", "price_precise.exe")


def parcel_book(tmp, m, keep_original):
    return tmp/("price_chain.exe" if m == 30 and keep_original else "price_precise.exe")


def slices(path, m, chunk=500_000):
    """Stable external grouping. Never load a full 50-cycle file into main memory."""
    if not 1 <= m <= 100 or chunk < 1 or path.stat().st_size % DETAIL.itemsize:
        raise ValueError("Invalid catalogue, chunk or partial parcel")
    with ExitStack() as stack:
        buckets = [stack.enter_context(tempfile.TemporaryFile(dir=path.parent)) for _ in range(m)]
        count = np.zeros(m, dtype=np.int64)
        with path.open("rb") as f:
            while len(rows := np.fromfile(f, dtype=DETAIL, count=chunk)):
                if ((rows["good"] >= m).any() or (rows["tick"] < FIRST).any()
                        or (rows["tick"] > END).any() or np.any(rows["tick"] < rows["birth"])
                        or not np.isfinite(rows["qty"]).all() or np.any(rows["qty"] <= 0)):
                    raise ValueError("Invalid parcel time, product or amount")
                order = np.argsort(rows["good"],kind="stable")
                cut = np.searchsorted(rows["good"], np.arange(m+1), sorter=order)
                for g,file in enumerate(buckets):
                    ids = order[cut[g]:cut[g+1]]
                    if len(ids):
                        file.write(rows[ids].tobytes())
                        count[g] += len(ids)
        if int(count.sum()) * DETAIL.itemsize != path.stat().st_size:
            raise ValueError("Incomplete grouping")
        for g,file in enumerate(buckets):
            file.seek(0)
            rows = np.fromfile(file, dtype=DETAIL)
            if len(rows) != count[g] or np.any(rows["good"] != g):
                raise ValueError("Mixed products")
            file.close()
            yield g, rows


def physical(lots, n, contacts, meetings, own, roles, g):
    # The reference physical account has 60-byte historical records.
    rows = route_records(lots)
    half = rows["tick"] <= MID
    size = MID-FIRST+1
    args = (n, contacts, meetings)
    all_rows, _ = good_routes(rows,*args,own.sum())
    early, previous = good_routes(rows[half],*args,own[:size].sum(),save=True)
    late, _ = good_routes(rows[~half],*args,own[size:].sum(),previous=previous)
    for k in TASKS:
        roles[k][g] = previous["strict"]["roles"][k]
    fresh, _ = good_routes(rows[(~half)&(rows["birth"]>MID)],*args,0.,previous=previous)
    late["strict"].update(fresh_volume=fresh["traced"],fresh_ends=fresh["strict"]["prior_ends"],
                          fresh_full=fresh["strict"]["prior_full"])
    np.testing.assert_allclose(all_rows["total"],early["total"]+late["total"],rtol=2.e-10)
    return all_rows, early, late


def trace(e, folder, archive, tmp, stage, keep_original=True):
    n,m = e.config.population,e.config.goods
    contacts = np.zeros((n,n),dtype=bool)
    meetings = np.zeros_like(contacts)
    links(e.state.friend_id,contacts)
    opening = opening_links(e.state.friend_id)
    original = history(folder,START+1,END)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    stats = dict(settled=0,proposed=0,matched_cycles=0)
    flow, late_flow = hashlib.sha256(), hashlib.sha256()
    late_trades = 0
    people = {k:[] for k in ("living","fixed","income","production","assets","volume","skill")}
    activity, pairs = [], []
    stream = Chronological(parcel_book(tmp,m,keep_original),stage,e.state.stock,START+1,FIRST,END,archive=archive)
    reports = []
    try:
        for tick in range(START+1,END+1):
            pre = {key:getattr(e.state,key).copy() for key in KEYS}
            before = pre["stock"]
            metrics = _metrics_payload(e.step(),e)
            t = as_trades(e)
            decisions = decision_hashes(e,t)
            del e._price_attempts
            previous, keys = original[tick]
            if (e.cycle!=tick or metrics!=previous or any(keys[k]!=v for k,v in decisions.items())
                    or len(t)!=metrics["accepted_trade_count"] or not check_live(e)
                    or e._native_basket_execution["rayon_workers"]!=8):
                raise ValueError(f"Different history at cycle {tick}")
            signed = json.dumps([metrics,decisions],sort_keys=True,allow_nan=False).encode()
            flow.update(signed)
            if tick==FIRST-1:
                check_state(e,folder/"state_450")
            if tick>=FIRST:
                late_flow.update(signed)
                late_trades += len(t)
            stats["settled"] += len(t)
            stats["proposed"] += metrics["proposed_trade_count"]
            stats["matched_cycles"] += 1
            links(e.state.friend_id, contacts)
            meetings[t["actor"],t["peer"]] = True
            try:
                reports.append(stream.record(e,pre,t,keep_original=keep_original))
            except (ValueError, AssertionError) as err:
                raise ValueError(f"{folder} mismatch at {tick}: {err}") from err
            if tick>=FIRST:
                a = e.state.produced_this_period.astype(float)
                effective = a.sum(axis=0)**2/np.maximum((a*a).sum(axis=0),1e-20)
                top = a.max(axis=0)/np.maximum(a.sum(axis=0),1e-20)
                activity.append(np.stack([a.sum(axis=0),(a>0).sum(axis=0),effective,top]))
                outcomes, checks = account(e.config,e.state,before,t)
                if checks["max_error_fraction"] > 1:
                    raise ValueError("Unbalanced household ledger")
                for k in people:
                    people[k].append(outcomes[k])
                if tick<=MID:
                    pairs.append((t["actor"].copy(),t["peer"].copy()))
            if tick%50 == 0:
                print(folder.name,m,tick,"decisions matched",flush=True)
        books, totals = stream.close()
    except BaseException:
        stream.abort()
        raise
    check_state(e,folder/"state_500")
    aa, bb = [np.concatenate(v) for v in zip(*pairs)]
    network = trade_mix(aa,bb,np.ones(len(aa)),n)
    stats.update(verification=flow.hexdigest(), end_state="matched",
                 own=totals["own"].sum(axis=0).tolist(),
                 consumed_from_stock=totals["stock"].sum(axis=0).tolist(),
                 direct_use=totals["direct"].sum(axis=0).tolist(),
                 output=dict(zip(("quantity","count","effective","top"),
                                 np.mean(activity,axis=0).tolist(),strict=True)))
    late = dict(start=FIRST-1, cycles=END-FIRST+1, trades=late_trades, decisions=late_flow.hexdigest())
    return (stats, totals, stream.paths, books, contacts, meetings, opening,
            {k:np.stack(v) for k,v in people.items()}, network, late, reports)


def paired(first, second, lots, n, flags):
    counts, results = {}, {}
    for role in CHANNELS:
        left, right = first[role], second[role]
        record, chosen = overlap(left,right)
        if chosen is not None:
            v = witness_path(lots,n,FIRST,MID,chosen,role)
            if (v["link"] != record["fifo_path"]["route"][1:3]
                    or not np.isclose(v["used"],record["lifo_used"],rtol=1.e-9,atol=1.e-7)):
                raise ValueError("Inconsistent witness shipment")
            record["lifo_path"] = v
        both = common(left,right,record)
        ids = both["ids"].astype(np.int64)
        if len(ids) != record["sales"] or np.any((ids < 1) | (ids > len(flags))):
            raise ValueError("Invalid shared event")
        for j,k in enumerate(BOUND_FIELDS[1:]):
            record[k] = int(np.count_nonzero(flags[ids-1] & (1<<j)))
        if chosen is not None:
            record["required"] = [k for j,k in enumerate(BOUND_FIELDS[1:]) if flags[chosen-1] & (1<<j)]
        results[role] = select(both,flags,record,n)
        counts[role] = record
    return counts, results


def reopen(archive, write, stock, start=START, first=FIRST, end=END):
    """Reuse the recorded deals, but package opening inventory in the same way as the supplier study."""
    archive.flush()
    archive.seek(0)
    n,m = stock.shape
    if (start+1 >= first or first > end or stock.dtype != np.float64 or
            not np.isfinite(stock).all() or np.any(stock < 0)):
        raise ValueError("Invalid opening stock or split")
    size = 8*n*m
    if archive.read(24) != struct.pack("<4s5I", b"DCH2", n, m, start+1, first, end):
        raise ValueError("Wrong trace for reopening")
    write(struct.pack("<4s5I", b"DCH2", n, m, first, first, end))
    for tick in range(start+1,end+1):
        header = archive.read(8)
        if len(header) != 8:
            raise ValueError("Missing tick")
        actual, count = struct.unpack("<II", header)
        if actual != tick:
            raise ValueError("Broken event order")
        remaining = count*EVENT.itemsize+size
        if tick < first-1:
            archive.seek(remaining, 1)
            continue
        if tick == first-1:
            archive.seek(remaining-size, 1)
            if archive.read(size) != stock.astype("<f8",copy=False).tobytes():
                raise ValueError("Opening stock differs from independent restart")
            continue
        if tick == first:
            added = domestic(stock, OPEN, -1)[1]
            write(struct.pack("<II", tick, count+len(added)))
            write(added.tobytes())
        else:
            write(header)
        while remaining:
            chunk = archive.read(min(remaining, 8*1024*1024))
            if not chunk:
                raise ValueError("Partial transaction stream")
            write(chunk)
            remaining -= len(chunk)
    if archive.read(1):
        raise ValueError("Unexpected trailing events")


def short_supply(archive, tmp, stage, stock, made, channels, *, keep_original=True):
    """Apply the historical c450 initial condition only to the independently dated producer comparison."""
    n,m = stock.shape
    logs = [stage/("late_"+book+".dat") for book in POLICIES]
    cmd = [str(parcel_book(tmp,m,keep_original).resolve()), *map(str,logs), "--parcel-costs"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as runner:
        try:
            reopen(archive,runner.stdin.write,stock)
            output,_ = runner.communicate()
        except BaseException:
            if runner.poll() is None:
                runner.kill()
            runner.communicate()
            raise
        if runner.returncode:
            raise ValueError("Rejected short opening ledger")
    books = [json.loads(v) for v in output.splitlines()]
    result = {}
    for mode,log,entry in zip(POLICIES,logs,books,strict=True):
        if entry["lifo"] != (mode=="lifo"):
            raise ValueError("Wrong opening policy")
        table = np.asarray(entry["by_good"])
        np.testing.assert_allclose(table[:,0],stock.sum(axis=0),rtol=2.e-9,atol=1.e-6)
        np.testing.assert_allclose(table[:,1],made.sum(axis=(0,1)),rtol=2.e-9,atol=1.e-6)
        result[mode] = []
        for g,rows in slices(log,m):
            np.testing.assert_allclose(rows["qty"].sum(),table[g,11],rtol=2.e-9,atol=1.e-6)
            details = delivery(rows,made[:,:,g])
            verify_delivery(details,channels[mode][g]["repeat"])
            result[mode].append(details)
        if len(result[mode]) != m:
            raise ValueError("Short supplier table incomplete")
    return result


def compare_supply(early, short):
    """Report differences, not a tolerance-based replacement of the archived control."""
    exact = {"people","previous","production","active"}
    people = {"outside","direct_only","indirect_only","multiple","both","direct_users"}
    audit = dict(cells=0, changed=0, by_field={}, largest={}, examples=[])
    for book in POLICIES:
        for index,(left,right) in enumerate(zip(early[book],short[book],strict=True)):
            if left.keys()!=right.keys():
                raise ValueError("Producer classes changed")
            # JSON sorts object keys. Keep example selection and tied maxima stable on reload.
            for cohort, group in sorted(left.items()):
                other = right[cohort]
                if group.keys()!=other.keys():
                    raise ValueError("Producer fields changed")
                for name,x in sorted(group.items()):
                    y = other[name]
                    if not np.isfinite((x,y)).all():
                        raise ValueError("Non-finite producer observation")
                    audit["cells"] += 1
                    if x==y:
                        continue
                    if name in exact:
                        raise ValueError(f"Different production at {book} g{index} {cohort} {name}: {x}, {y}")
                    audit["changed"] += 1
                    audit["by_field"][name] = audit["by_field"].get(name,0)+1
                    entry = dict(book=book,good=index,cohort=cohort,variable=name,
                                 c300=x,c450=y,absolute=abs(x-y))
                    if len(audit["examples"]) < 5:
                        audit["examples"].append(entry)
                    unit = "members" if name in people else "units"
                    if unit not in audit["largest"] or audit["largest"][unit]["absolute"] < entry["absolute"]:
                        audit["largest"][unit] = entry
    return audit


def reconstruct(e, folder, archive, tmp, stage, *, keep_original=True):
    n,m = e.config.population,e.config.goods
    stats, totals, files, books, contacts, meetings, opening, people, network, late_meta, reports = trace(
        e,folder,archive,tmp,stage,keep_original)
    cohorts = earlier_groups(people,network)
    made = production(archive,n,m)
    for i, block in enumerate((slice(None,25),slice(25,None))):
        np.testing.assert_allclose(made[i].sum(axis=0),totals["production"][block].sum(axis=0),rtol=1.e-9)
    flags, assembly = read_assembly(tmp/"price_assembly.exe",archive,m,stats["settled"])
    results = dict(routes=stats, channels={}, suppliers={}, joint=[], sources=reports)
    total = {k:v.sum(axis=0) for k,v in totals.items()}
    owned = totals["own"]
    actual, pending = [], {}
    for label,log,book in zip(POLICIES,files,books,strict=True):
        flags_by_role = {k:np.zeros((m,n),bool) for k in TASKS}
        parts = dict(all=[],early=[],late=[],parcels=0,balances=book)
        detail, sources = [], []
        delivered = np.zeros((4,m))
        for g,lots in slices(log,m):
            parts["parcels"] += len(lots)
            np.testing.assert_allclose(lots["qty"].sum(),total["received"][g],rtol=2.e-9,atol=1.e-6)
            for k in range(4):
                delivered[k,g] = np.bincount(np.zeros(np.count_nonzero(lots["length"]>k+1),dtype=np.int8),
                                             weights=lots["qty"][lots["length"]>k+1],minlength=1)[0]
            rows = physical(lots,n,contacts,meetings,owned[:,g],flags_by_role,g)
            for key, entry in zip(("all","early","late"),rows,strict=True):
                parts[key].append(dict(good=g,**entry))
            r = onward(lots,n,contacts,meetings,opening)
            r["who"] = follow(lots,n,MID,cohorts)
            r["repeat"] = two_periods(lots,n,FIRST,MID,END)
            r["breadth"] = passage(lots,n)
            r["reach_detail"] = indirect_reach(lots,n,contacts,meetings,r["reach"])
            r["assembly"] = assembly[g]
            np.testing.assert_allclose([r["observed"],r["via_two"]],
                                      [rows[0]["traced"],rows[0]["two"]+rows[0]["three_plus"]],rtol=1.e-9)
            np.testing.assert_allclose([r["repeat"]["early_all"]+r["repeat"]["late_all"],r["repeat"]["late"]],
                                       [r["observed"],r["who"]["origin"]["total"]],rtol=1.e-9,atol=1.e-6)
            origins = delivery(lots,made[:,:,g])
            verify_delivery(origins,r["repeat"])
            sources.append(origins)
            events = sales(lots,n)
            if any(r["repeat"]["strict"][role]["shipments"] != len(events[role]["ids"]) for role in CHANNELS):
                raise ValueError("Unexpected number of shipments")
            if label == "fifo":
                pending[g] = events
            else:
                r["consensus"], joint = paired(pending.pop(g),events,lots,n,flags)
                results["channels"]["fifo"][g]["consensus"] = r["consensus"]
                results["joint"].append(joint)
            detail.append(r)
        parts["career"] = career(flags_by_role,people,network)
        if len(detail) != m or parts["parcels"]*DETAIL.itemsize != log.stat().st_size:
            raise ValueError("Incomplete external grouping")
        stats[label] = parts
        results["channels"][label] = detail
        results["suppliers"][label] = sources
        actual.append(delivered)
        print(folder.name,label,parts["parcels"],"parcels reconstructed",flush=True)
    if pending or len(results["joint"]) != m:
        raise ValueError("Not all transfers paired")
    # Transfer constraints are independent across goods, not across dates.
    splits = 6 if m==30 else 20
    proof = bounded_accounts(tmp/"price_bound.exe",archive,tmp,splits)
    results["bounds"] = accounts(proof,actual,total)
    results["partitions"] = splits
    with np.load(folder/"state_450"/"checkpoint_latest.npz") as point:
        stock = point["state__stock"]
    results["warm_suppliers"] = results["suppliers"]
    results["suppliers"] = short_supply(archive,tmp,stage,stock,made,results["channels"],keep_original=keep_original)
    results["supplier_meta"] = late_meta
    results["opening_audit"] = compare_supply(results["warm_suppliers"],results["suppliers"])
    return results


def settings(folder, tmp):
    info = json.loads((folder/"trial.json").read_bytes())
    state = verified_states(folder,info)
    if (info["native"] != digest(native_binary_path()) or state["cycles"] != END
            or info["start"] != 0 or info["end"] != END or info["config"]["population"] != 10000
            or info["config"]["goods"] not in (30,100)
            or info["config"]["active_acquaintances"] != 100 or info["config"]["acquaintances"] != 100):
        raise ValueError("Wrong executable, dimensions or history")
    for start in (START,FIRST-1,END):
        for suffix,key in state["archives"][f"state_{start}"].items():
            if digest(folder/f"state_{start}"/f"checkpoint_latest.{suffix}") != key:
                raise ValueError(f"Different state at {start}")
    return dict(history=digest(folder/"complete.json"), source=folder.as_posix(),
                dimensions=[10000,info["config"]["goods"],100], native=info["native"],
                 start=state["archives"]["state_300"], end=state["archives"]["state_500"],
                 late_start=state["archives"]["state_450"],
                executables={p:digest(tmp/p) for p in PROGRAMS},
                scripts={p:digest(Path(__file__).with_name(p)) for p in SCRIPTS})


def reference(package, old):
    """For the 30-good gate require agreement with all four prior observers."""
    stamp = package["inputs"]
    folder = Path(stamp["source"])
    suffix = "deep10" if folder.name.startswith("2129_") else "deep10b"
    name = folder.name+"_300_150_50.json"
    f = old/f"price_chains_{suffix}"/name
    c = old/f"price_channels_{suffix}"/name
    j = old/"price_joint"/f"10000_{folder.name}.json"
    s = old/"price_suppliers"/j.name
    a,b,p,q = [json.loads(k.read_bytes()) for k in (f,c,j,s)]
    if (a["source"] != stamp["source"] or a["checkpoint"] != stamp["start"]["npz"]
            or a["binary"] != stamp["native"] or b["reference"] != digest(f)
            or any(t["identifier"]["channel"] != digest(c) for t in (p,q))):
        raise ValueError("Different source cases")
    for k,v in package["routes"].items():
        if v != a[k]:
            raise ValueError(f"Route difference at {k}")
    for mode in POLICIES:
        for i,(current, earlier) in enumerate(zip(package["channels"][mode],b[mode],strict=True)):
            if current != earlier:
                raise ValueError(f"Channel difference in {mode} g{i}: "
                                 f"{[k for k in current if current[k]!=earlier.get(k)]}")
    if package["bounds"] != b["bounds"] or package["joint"] != p["goods"]:
        raise ValueError("Different physical bounds or paired sales")
    meta = package["supplier_meta"]
    if (q["identifier"]["start"]!=meta["start"] or meta["start"]!=FIRST-1
            or q["identifier"]["initial"]!=stamp["late_start"]["npz"]
            or q["identifier"]["script"]!=stamp["scripts"]["price_supplier_routes.py"]
            or any(q[k]!=meta[k] for k in ("trades","decisions","cycles"))):
        raise ValueError("Different producer restart")
    if package["suppliers"] != q["results"]:
        detail = compare_supply(package["suppliers"],q["results"])
        raise ValueError(f"Different producer classification: {detail}")
    if package["opening_audit"]!=compare_supply(package["warm_suppliers"],package["suppliers"]):
        raise ValueError("Different opening-stock audit")
    return {k.as_posix():digest(k) for k in (f,c,j,s)}


def run(folder, dest, tmp, old, gate):
    stamp = settings(folder,tmp)
    if stamp["dimensions"][1] == 100:
        control = json.loads(gate.read_bytes())
        if (control["inputs"]["dimensions"] != [10000,30,100] or
                any(control["inputs"][k] != stamp[k] for k in ("native","executables","scripts"))
                or reference(control,old) != control["compatibility"]):
            raise ValueError("Incomplete 30-good validation")
        stamp["gate"] = digest(gate)
    out = dest/f'{stamp["dimensions"][1]}_{folder.name}.json'
    if out.exists():
        result = json.loads(out.read_bytes())
        if result["inputs"] != stamp:
            raise ValueError(f"Different audit: {out}")
    else:
        with tempfile.TemporaryFile(dir=tmp) as archive, tempfile.TemporaryDirectory(dir=tmp) as scratch:
            e = load_checkpoint(folder/"state_300")
            if e.cycle != START or [e.config.population,e.config.goods,e.config.acquaintances] != stamp["dimensions"]:
                raise ValueError("Incorrect opening state")
            result = dict(inputs=stamp,**reconstruct(e,folder,archive,tmp,Path(scratch)))
    if stamp["dimensions"][1] == 30:
        try:
            proof = reference(result,old)
        except (ValueError, KeyError, AssertionError):
            if not out.exists():
                _atomic_write_json(tmp/("unverified_"+out.name),result)
            raise
        if result.setdefault("compatibility",proof) != proof:
            raise ValueError("Archived measurement changed")
    if not out.exists():
        _atomic_write_json(out,result)
    print(out.name,"verified",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--old",type=Path,default=Path("experiment_results"))
    p.add_argument("--gate",type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    _worker_setup(8)
    with AwakeGuard():
        for path in args.folders:
            run(path,args.out,args.tmp,args.old,args.gate or args.out/"30_2129_buffer-hold.json")
