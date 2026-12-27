"""Did the same assembler keep sourcing from and delivering to the same people?

Read-only observer of 451-550. Group by product *before* grouping by counterparty.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import verify_checkpoint
from scripts.observe_price_chains import history
from scripts.price_assortment_routes import slices
from scripts.price_chain_repeats import classify
from scripts.price_chain_routes import CUTS
from scripts.price_lot_sources import Chronological, KEYS
from scripts.price_relationships import (N, M, SLOTS, GATES, BOOKS, TODAY, FILES, advance, common,
                                         checked_schedule, align, qualified)
from scripts.price_sale_days import (Discard, POLICIES, FIRST, MID, END, LENGTH, goods_by_period,
                                    movements, observe, verify)
from scripts.price_shelf_future import launch, SEEDS

ROLES = ("onward", "farm_hub", "collector_wholesale")
FIELDS = ("in", "out", "supplier", "customer", "via_in", "via_out")
KEYS_TO_KEEP = (*FIELDS[:4], "via")
MODES = ("all", "shared", "extra")


def material_days(ids, day, qty, start, good):
    """One bit per sufficiently large day; add all fragments of an edge first."""
    if (ids.ndim!=1 or day.shape!=ids.shape or qty.shape!=ids.shape or ids.dtype.kind not in "ui"
            or day.dtype.kind not in "ui" or np.any(ids<0) or np.any(ids>=N**3)
            or not 0<=good<100 or not np.isfinite(qty).all() or np.any(qty<=0)
            or start not in (FIRST,MID+1) or np.any(day<start) or np.any(day>=start+LENGTH)):
        raise ValueError("Invalid input to assembly schedule")
    code = ids.astype(np.int64)*LENGTH + day.astype(np.int64)-start
    daily, inverse = np.unique(code,return_inverse=True)
    amount = np.bincount(inverse,weights=qty).astype(float,copy=False)
    keys, first = np.unique(daily//LENGTH,return_index=True)
    flags = np.where(amount >= (good+1)**2,TODAY[daily%LENGTH],np.uint32(0))
    bits = np.bitwise_or.reduceat(flags,first)
    values = np.add.reduceat(amount,first)
    return checked_schedule(keys,bits,values)


def schedules(parcel, good, start, n, ends):
    """Match both dates on the same delivered material, not by joining unrelated transfers."""
    if not 3<=n<=N or np.any(parcel["good"]!=good) or np.any(parcel["length"]<4):
        raise ValueError("Wrong product or incomplete route")
    supplier = parcel["route"][:,0].astype(np.int64)
    actor,buyer,sold,qty = movements(parcel,n,ends)
    serial = parcel["first"]
    arrived = FIRST + np.searchsorted(ends,serial,side="left")
    if (np.any(supplier>=n) or np.any(supplier==actor) or np.any(supplier==buyer)
            or np.any(serial==0) or np.any(serial>=parcel["second"])
            or np.any(arrived<parcel["birth"]) or np.any(arrived>sold)):
        raise ValueError("Invalid production or receipt")
    origin = actor*n+supplier
    chain = origin*n+buyer
    labels = ((actor,arrived),(actor,sold),(origin,arrived),(actor*n+buyer,sold),
              (chain,arrived),(chain,sold))
    return {f:material_days(k,d,qty,start,good) for f,(k,d) in zip(FIELDS,labels,strict=True)}


def describe(rows, good, ends):
    out=[]
    for group,start in zip(goods_by_period(rows),(FIRST,MID+1),strict=True):
        branch=group[group["length"]>=4]
        flags,_=classify(branch,N,CUTS["strict"])
        item={}
        for job in ROLES:
            selected = branch if job=="onward" else branch[flags[job]]
            item[job] = schedules(selected,good,start,N,ends)
        out.append(item)
    return out


def accepted(data, gate):
    eligible = {field:qualified(data[field],gate) for field in FIELDS}
    eligible["via"] = common(eligible.pop("via_in"),eligible.pop("via_out"))
    return eligible


def link_counts(series,n=N):
    if len(series)!=4:
        raise ValueError("Four disjoint intervals are required")
    before={k:common(series[0][k],series[1][k]) for k in KEYS_TO_KEEP}
    after={k:common(series[2][k],series[3][k]) for k in KEYS_TO_KEEP}
    old=common(before["in"],before["out"])
    new=common(after["in"],after["out"])
    still=common(old,new)
    stable_sources=common(before["supplier"],after["supplier"])
    stable_buyers=common(before["customer"],after["customer"])
    via=common(before["via"],after["via"])
    upstream=common(still,np.unique(stable_sources//n))
    downstream=common(still,np.unique(stable_buyers//n))
    both=common(upstream,downstream)
    linked=np.unique(via//(n*n))
    if (len(common(linked,both))!=len(linked) or
            not np.isin(via//n,stable_sources,assume_unique=False).all() or
            not np.isin(via//(n*n)*n+via%n,stable_buyers,assume_unique=False).all()):
        raise ValueError("A route has no supporting relationship")
    return dict(origin=len(old),future=len(new),continued=len(still),entrants=len(new)-len(still),
                same_supplier=len(upstream),same_customer=len(downstream),both=len(both),
                route=len(linked),neither=len(still)-len(upstream)-len(downstream)+len(both),
                sources=len(before["supplier"]),sources_left=len(stable_sources),
                buyers=len(before["customer"]),buyers_later=len(after["customer"]),
                buyers_left=len(stable_buyers),paths=len(before["via"]),paths_later=len(after["via"]),
                paths_left=len(via))


def statistics(periods,job):
    books = {b:[p[job] for p in periods[b]] for b in POLICIES}
    books["joint"]=[{k:align(a[k],b[k]) for k in FIELDS}
                    for a,b in zip(*(books[k] for k in POLICIES),strict=True)]
    values={}
    for book,windows in books.items():
        scores={}
        for gate in GATES:
            counts=link_counts([accepted(row,gate) for row in windows])
            if counts["neither"]<0:
                raise ValueError("Non-nested groups")
            scores[str(gate)]=counts
        values[book]=scores
    for gate in map(str,GATES):
        for k,t in values["joint"][gate].items():
            if k not in ("neither","entrants") and t>min(values[b][gate][k] for b in POLICIES):
                raise ValueError("Consensus exceeded individual books")
    return values


def combine(details,selection):
    groups={"all":details,"shared":details[:M],"extra":details[M:]}
    records=groups[selection]
    if not records:
        raise ValueError("No goods for this choice")
    result={}
    for job in ROLES:
        result[job]={}
        for book in BOOKS:
            result[job][book]={}
            for gate in map(str,GATES):
                rows=[p[job][book][gate] for p in records]
                total={k:sum(r[k] for r in rows) for k in rows[0]}
                if total["entrants"]+total["continued"]!=total["future"]:
                    raise ValueError("Entrants and continuations must account for the whole later group")
                result[job][book][gate]=total
    return result


def save_days(path, windows):
    # Only IDs with at least one material day can qualify at any threshold.
    data={}
    for i,w in enumerate(windows):
        for role,fields in w.items():
            for kind,(keys,mask,_) in fields.items():
                stem=f"{i}_{role}_{kind}"
                gate=mask>0
                data[stem+"_ids"]=keys[gate]
                data[stem+"_mask"]=mask[gate]
    np.savez(path,**data)


def load_days(path):
    with np.load(path,allow_pickle=False) as data:
        def entry(prefix):
            keys,mask=data[prefix+"_ids"],data[prefix+"_mask"]
            if (np.any(mask==0) or np.any(mask>>LENGTH) or np.any(keys[1:]<=keys[:-1])
                    or len(keys)!=len(mask)):
                raise ValueError("Invalid cached schedule")
            return keys,mask,None
        return [{r:{f:entry(f"{i}_{r}_{f}") for f in FIELDS} for r in ROLES} for i in range(2)]


def replay(folder, tmp, staging, scratch, seed, m, opening, expected, raw, target):
    first=opening==FIRST-1
    e=launch(folder/f"state_{opening}",opening,seed,m)
    if (e.state.stock.dtype!=np.float64 or
            not np.array_equal(e.state.base_need,np.broadcast_to(np.arange(1,m+1)**2,(N,m)))):
        raise ValueError("Wrong baseline units or stock precision")
    if first:
        saved=history(folder,FIRST,END)
        expected_metrics=expected["observed"]
    else:
        journal=target/"observations.json"
        if digest(journal)!=expected["journal"]:
            raise ValueError("Continuation journal changed")
        logs=json.loads(journal.read_bytes())["rows"]
        saved={r["cycle"]:(r["metrics"],r["decisions"]) for r in logs}
        if len(saved)!=2*LENGTH or len(logs)!=len(saved):
            raise ValueError("Incomplete continuation")
        expected_metrics=expected["metrics"]
    sig=hashlib.sha256()
    stream=Chronological(tmp/"price_precise.exe",staging,e.state.stock,FIRST,FIRST,END,archive=Discard())
    totals=[]
    attempts=0
    try:
        for i in range(1,2*LENGTH+1):
            t=opening+i
            pre={k:getattr(e.state,k).copy() for k in KEYS}
            trades,p,keys=advance(e,t)
            if (p,keys)!=saved[t]:
                raise ValueError(f"{folder} differs at {t}")
            sig.update(json.dumps([p,keys],sort_keys=True,allow_nan=False).encode())
            attempts+=p["proposed_trade_count"]
            totals.append(len(trades))
            stream.record(SimpleNamespace(cycle=FIRST-1+i,config=e.config,state=e.state),
                          pre,trades,keep_original=False)
            if i%LENGTH==0:
                if not first:
                    fields=verify_checkpoint(e,target/f"state_{t}")
                    if fields!=expected["states"][str(t)]["fields"]:
                        raise ValueError("Continuation state size changed")
                elif t==END:
                    verify_checkpoint(e,folder/"state_500")
                print(m,seed,t,"decision check",flush=True)
        checks,flows=stream.close()
    except BaseException:
        stream.abort()
        raise
    metrics=dict(start=opening,cycles=len(totals),trades=sum(totals),decisions=sig.hexdigest())
    ends=np.cumsum(totals,dtype=np.int64)*2
    if (metrics!=expected_metrics or attempts!=expected["attempts"]
            or first and (ends.tolist()!=expected["ends"] or raw["supplier_meta"]!=metrics)):
        raise ValueError("Control decisions no longer match")
    fresh={}
    for book,file,check in zip(POLICIES,stream.paths,checks,strict=True):
        if check["lifo"]!=(book=="lifo"):
            raise ValueError("Incorrect book")
        mass=[]
        for g,rows in slices(file,m):
            if g!=len(mass):
                raise ValueError("Unordered products")
            np.testing.assert_allclose(rows["qty"].sum(),flows["received"][:,g].sum(),
                                       rtol=2.e-9,atol=1.e-6)
            item=describe(rows,g,ends)
            if first:
                previous=expected["products"][book][g]
                ref=observe(rows,g,N,ends,raw["channels"][book][g])
                if previous!=ref:
                    raise ValueError("Historical material sale days changed")
                for job in ROLES:
                    for gate in GATES:
                        buyers=common(*(qualified(d[job]["customer"],gate) for d in item))
                        if len(buyers)!=ref["jobs"][job]["link"][f"count_material_{gate}"]:
                            raise ValueError("Wrong number of repeat customers")
            save_days(scratch/f"{opening}_{book}_{g}.npz",item)
            mass.append([float(part["qty"].sum()) for part in goods_by_period(rows)])
        if len(mass)!=m:
            raise ValueError("Incomplete set of products")
        fresh[book]=np.asarray(mass).sum(axis=0).tolist()
    return dict(metrics=metrics,attempts=attempts,fresh_external=fresh)


def check_prior(combined, ref):
    for job in ROLES:
        for book in BOOKS:
            for gate,counts in combined[job][book].items():
                row=ref[job][book][gate]
                if (counts["buyers"]!=row["origin"] or counts["buyers_left"]!=row["continued"]
                        or counts["buyers_later"]!=row["future"]):
                    raise ValueError("Recurring buyers differ from the 30-good control")


def product_report(work,m):
    details=[]
    for g in range(m):
        periods={book:sum((load_days(work/f"{op}_{book}_{g}.npz") for op in (FIRST-1,END)),[])
                 for book in POLICIES}
        details.append({job:statistics(periods,job) for job in ROLES})
    return dict(bands={band:combine(details,band) for band in MODES if m>M or band!="extra"},
                products=details)


def calculate(runs,tmp,root,size,seed,future,prior):
    tag=f"{seed}_stocked-hold"
    folder=runs/("price_ten" if size==M else "price_assortment")/tag
    dest=runs/("price_relationships" if size==M else "price_shelf_future")/tag
    raw,stamp=verify(folder,root,tmp)
    source=root/"price_sale_days"/f"{size}_{tag}.json"
    previous=json.loads(source.read_bytes())
    proof=future["proof"][str(seed)]
    later=future["followup"][str(seed)]
    if (proof["source"]!=source.as_posix() or proof["original"]!=digest(source)
            or proof["experiment"]!=previous["observed"] or proof["attempts"]!=previous["attempts"]
            or stamp!=previous["inputs"] or stamp["manifest"]["dimensions"]!=[N,size,SLOTS]
            or later["folder"]!=dest.as_posix() or set(later["states"])!={"525","550"}
            or any(digest(dest/f"state_{t}"/f"checkpoint_latest.{ext}")!=code
                   for t,item in later["states"].items() for ext,code in item["hashes"].items())):
        raise ValueError("Missing or altered delivery study")
    checks={}
    with tempfile.TemporaryDirectory(dir=tmp) as path:
        for opening,control in ((FIRST-1,previous),(END,later)):
            with tempfile.TemporaryDirectory(dir=tmp) as staging:
                checks[str(opening)]=replay(folder,tmp,Path(staging),Path(path),seed,size,
                                            opening,control,raw,dest)
        result=product_report(Path(path),size)
    if size==M:
        check_prior(result["bands"]["all"],prior[tag]["roles"])
        for start,k in (("450","early"),("500","later")):
            if any(value!=prior[tag][k][name] for name,value in checks[start].items()):
                raise ValueError("Different partitions of historical quantities")
    return dict(seed=seed,goods=size,checks=checks,**result)


def flatten(cases):
    for c in cases.values():
        for group,items in c["bands"].items():
            for role,books in items.items():
                for book,tests in books.items():
                    for gate,row in tests.items():
                        yield dict(goods=c["goods"],seed=c["seed"],band=group,role=role,
                                   book=book,days=int(gate),**row)


def run(runs,tmp,root):
    if priority()!=64:
        raise ValueError("Require Idle priority")
    paths=[root/"price_shelf_future.json",root/"price_relationships.json",root/"price_shelf_memory.json"]
    test,ref,training=(json.loads(p.read_bytes())for p in paths)
    if (test["controls"]!=digest(paths[1]) or test["training"]!=digest(paths[2])
            or any(digest(Path(__file__).with_name(k))!=v for k,v in test["methods"].items())
            or any(test["cases"][m]["proof"]!=training["cases"][m]["proof"] for m in ("30","100"))):
        raise ValueError("Previous decisions or reference code changed")
    methods=(*FILES,"price_shelf_future.py", "measure_price_cycles.py",Path(__file__).name)
    cache=root/"price_sourcing"
    cache.mkdir(exist_ok=True)
    inputs=dict(files={p.name:digest(p) for p in paths},exe=digest(tmp/"price_precise.exe"),
                sources={s:digest(Path(__file__).with_name(s)) for s in methods})
    cases={}
    for m in (30,100):
        for seed in SEEDS:
            case=f"{m}_{seed}"
            file=cache/f"{case}.json"
            if file.exists():
                entry=json.loads(file.read_bytes())
                if (entry["inputs"]!=inputs or entry["case"]!=case or len(entry["result"]["products"])!=m
                        or (entry["result"]["seed"],entry["result"]["goods"])!=(seed,m)):
                    raise ValueError("Stale assembly results")
                cases[case]=entry["result"]
            else:
                r=calculate(runs,tmp,root,m,seed,test["cases"][str(m)],ref["cases"])
                cases[case]=r
                _atomic_write_json(file,dict(case=case,inputs=inputs,result=r))
            print(case, cases[case]["bands"]["all"]["farm_hub"]["joint"]["3"],flush=True)
    rows=list(flatten(cases))
    out=root/"price_sourcing.csv"
    with out.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _atomic_write_json(out.with_suffix(".json"),dict(cases=cases,inputs=inputs,table=digest(out)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    args=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.runs,args.tmp,args.results)
