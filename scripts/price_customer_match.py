"""Did an earlier role identify repeat customers, conditional on observed prior demand?"""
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
from scripts.price_lot_sources import Chronological, KEYS
from scripts.price_sale_days import Discard, POLICIES, EXAMPLE, goods_by_period, verify
from scripts.price_assortment_routes import slices
from scripts.price_relationships import (N, M, SLOTS, LENGTH, FIRST, END, JOBS, FILES,
                                         start, advance, pack, present, common, tagged, qualified,
                                         collect, listed, overlap)


def deliveries(t, n=N, m=M):
    """Treat both goods as physically directed transfers. There is no direction of barter."""
    a, b = t["actor"], t["peer"]
    if (np.any(a==b) or np.any(a<0) or np.any(b<0) or np.any(a>=n) or np.any(b>=n)
            or any(np.any(t[g]<0) or np.any(t[g]>=m) for g in ("x","y"))):
        raise ValueError("Invalid party or product")
    keys = np.concatenate((pack(t["y"],a,b,n),pack(t["x"],b,a,n)))
    amounts = np.concatenate((t["y_net"],t["x_net"]))
    if not np.all(np.isfinite(amounts)) or np.any(amounts<=0):
        raise ValueError("Invalid transfer")
    daily, ix = np.unique(keys,return_inverse=True)
    return daily, np.bincount(ix, weights=amounts, minlength=len(daily)).astype(float)


def period(days):
    if (len(days)!=LENGTH or any(len(ids)!=len(q) or np.any(ids[1:]<=ids[:-1]) for ids,q in days)):
        raise ValueError("Missing or repeated daily sales")
    keys, counts = np.unique(np.concatenate([t[0] for t in days]),return_counts=True)
    amount = np.zeros(len(keys),float)
    for ids,q in days:
        amount[np.searchsorted(keys,ids)] += q
    if np.any(amount<=0) or not np.isfinite(amount).all() or np.any(counts>LENGTH):
        raise ValueError("Invalid cumulative amounts")
    return keys, counts, amount


def customer_pool(first, second, n=N):
    x,y = first,second
    keys = common(x[0][x[1]>=3], y[0][y[1]>=3])
    return keys, tuple((days[ix],qty[ix]) for ids,days,qty in (first,second)
                       for ix in [np.searchsorted(ids,keys)])


def strata(pool, friends):
    keys, data = pool
    n = len(friends)
    left,right = listed(keys%(n*n),friends)
    days = [np.searchsorted([5,10],d) for d,_ in data]
    if any(np.any(d<3) or np.any(d>LENGTH) for d,_ in data):
        raise ValueError("Wrong baseline day class")
    seller = keys//n
    visits = ((seller*3+days[0])*3+days[1])*4 + 2*left+right
    quantity = data[0][1]+data[1][1]
    units = (keys//(n*n)+1)**2
    exponents = np.frexp(quantity/units)[1].astype(np.int64)
    if np.any(quantity<=0) or not np.isfinite(quantity).all():
        raise ValueError("Nonpositive customer amounts")
    return {"seller": seller, "contact_days":visits, "volume":visits*4096 + exponents}


def rate(a, b):
    return float(a/b) if b else None


def comparisons(group, earlier, outcomes):
    """Standardize comparison risks to the observed mix of prior role holders."""
    if (group.ndim!=1 or not earlier.shape==group.shape or earlier.dtype!=bool
            or any(u.shape!=group.shape or u.dtype!=bool for u in outcomes.values())):
        raise ValueError("Invalid relationship risk set")
    _, index, n = np.unique(group,return_inverse=True,return_counts=True)
    a = np.bincount(index[earlier],minlength=len(n))
    use = (a>0)&(a<n)
    target = int(a[use].sum())
    report = dict(cells=int(use.sum()), exposed=target, controls=int((n-a)[use].sum()),
                  excluded=int(a.sum())-target, results={})
    for name,later in outcomes.items():
        b = np.bincount(index[later],minlength=len(n))
        ab = np.bincount(index[later & earlier],minlength=len(n))
        observed = int(ab[use].sum())
        expected = float((a[use]*b[use]/n[use]).sum())
        controls = float((a[use]*(b[use]-ab[use])/(n[use]-a[use])).sum())
        report["results"][name] = dict(total=int(ab.sum()), events=observed,
                expected=expected if target else None, role_rate=rate(observed,target),
                control_rate=rate(controls,target), gap=rate(observed-controls,target),
                support=int(a[use & (b>0) & (b<n)].sum()))
    return report


def trading(days, person, other, g, n=N):
    summary = {}
    for direction in ("sent","received"):
        dates, people, pair = [],set(),[]
        total = 0.
        for date,(ids,net) in days.items():
            src,dst = ids//n%n, ids%n
            sale = direction=="sent"
            mask = ((src if sale else dst)==person)&(ids//(n*n)==g)
            if np.any(mask):
                who = (dst if sale else src)[mask]
                people.update(who.tolist())
                dates.append(date)
                if np.any(who==other):
                    pair.append(date)
                total += float(net[mask].sum())
        summary[direction]=dict(days=dates,customers=len(people),bilateral=pair,net=total)
    return summary


def summarize(early, later, friends, control):
    raw = early["raw"]+later["raw"]
    pool = customer_pool(*raw[:2])
    keys = pool[0]
    conditions = strata(pool,friends)
    next_sale = [present(ids,keys) for ids,_,_ in raw[2:]]
    frequent = [present(ids[count>=3],keys) for ids,count,_ in raw[2:]]
    output = {}
    for role in JOBS:
        ref = control["roles"][role]["joint"]["3"]
        records = early["schedules"][role]+later["schedules"][role]
        past = overlap(*records[:2],3)
        new = [qualified(d,3) for d in records[2:]]
        previous = present(past,keys)
        now,end = [present(ids,keys) for ids in new]
        outcomes = dict(any_sale=next_sale[0]&next_sale[1], repeat=frequent[0]&frequent[1],
                        next_role=now, final_role=end, role=now&end)
        proof = dict(origin=int(previous.sum()),next=int((previous & now).sum()),
                     final=int((previous & end).sum()),future=len(common(*new)),
                     same_sale=int((previous & outcomes["any_sale"]).sum()),
                     continued=int((previous & outcomes["role"]).sum()))
        if (len(past)!=proof["origin"] or any(proof[k]!=ref[k] for k in proof) or
                np.any(outcomes["role"] & ~outcomes["repeat"])):
            raise ValueError(f"{role}: different role or transfer continuity")
        output[role]=dict(check=proof,repeat=int((previous & outcomes["repeat"]).sum()),
                          tests={k:comparisons(b,previous,outcomes)for k,b in conditions.items()})
    return dict(pool=len(keys), roles=output)


def observe(e, tmp, staging, expected, boundary):
    reference = expected["metrics"]
    opening = reference["start"]
    if (e.cycle!=opening or opening not in (450,500) or reference["cycles"]!=50
            or e.state.stock.dtype!=np.float64 or (N,M,SLOTS)!=(10000,30,100)):
        raise ValueError("Invalid history")
    observer = Chronological(tmp/"price_precise.exe",staging,e.state.stock,FIRST,FIRST,END,archive=Discard())
    decision = hashlib.sha256()
    totals,raw,days,example = [],[],{},[]
    g,person,other = EXAMPLE
    attempts = 0
    try:
        for i in range(1,2*LENGTH+1):
            t = opening+i
            pre = {k:getattr(e.state,k).copy() for k in KEYS}
            sales,r,keys = advance(e,t)
            decision.update(json.dumps([r,keys],sort_keys=True,allow_nan=False).encode())
            attempts += r["proposed_trade_count"]
            totals.append(len(sales))
            ledger = SimpleNamespace(cycle=FIRST-1+i,config=e.config,state=e.state)
            observer.record(ledger,pre,sales,keep_original=False)
            days[t]=deliveries(sales)
            if i%LENGTH==0:
                raw.append(period(list(days.values())))
                example.append({str(a):trading(days,a,b,g) for a,b in ((person,other),(other,person))})
                days.clear()
                print(t,"customer days",len(raw[-1][0]),flush=True)
        checks, flows = observer.close()
    except BaseException:
        observer.abort()
        raise
    if (attempts!=expected["attempts"] or decision.hexdigest()!=reference["decisions"]
            or sum(totals)!=reference["trades"]):
        raise ValueError("Decisions or reports changed")
    fields = verify_checkpoint(e,boundary)
    ends = np.cumsum(totals,dtype=np.int64)*2
    books = {}
    for book,file,check in zip(POLICIES,observer.paths,checks,strict=True):
        if check["lifo"]!=(book=="lifo"):
            raise ValueError("Wrong lot order")
        panel = []
        amounts = []
        for g,rows in slices(file,M):
            if g!=len(panel):
                raise ValueError("Invalid product order")
            np.testing.assert_allclose(rows["qty"].sum(),flows["received"][:,g].sum(),
                                       rtol=2.e-9,atol=1.e-6)
            panel.append(tagged(rows,ends,g))
            amounts.append([float(a["qty"].sum()) for a in goods_by_period(rows)])
        if len(panel)!=M or np.asarray(amounts).sum(axis=0).tolist()!=expected["fresh_external"][book]:
            raise ValueError("Fresh delivery mass changed")
        books[book] = panel
    joint = {r:[collect(books,r,"joint",j) for j in (0,1)] for r in JOBS}
    return dict(raw=raw,schedules=joint,example=example,
                proof=dict(fields=fields,decisions=decision.hexdigest(),attempts=attempts,trades=sum(totals)))


def analyze(folder, destination, tmp, root, control):
    _, stamp = verify(folder,root,tmp)
    if (stamp!=control["inputs"]["stamp"] or
            control["inputs"]["methods"]!={k:digest(Path(__file__).with_name(k)) for k in FILES} or
            json.loads((destination/"results.json").read_bytes())!=control):
        raise ValueError("Customer records no longer tied to the archived histories")
    for date,save in control["later"]["states"].items():
        for ext,code in save["hashes"].items():
            if digest(destination/f"state_{date}"/f"checkpoint_latest.{ext}")!=code:
                raise ValueError("Follow-up state changed")
    halves = []
    for name, opening, boundary in (("early",450,folder/"state_500"),
                                     ("later",500,destination/"state_550")):
        engine = start(folder/f"state_{opening}",opening)
        if opening==500:
            friends = engine.state.friend_id.copy()
        with tempfile.TemporaryDirectory(dir=tmp) as staging:
            halves.append(observe(engine,tmp,Path(staging),control[name],boundary))
        del engine
    result = summarize(*halves,friends,control)
    _,a,b = EXAMPLE
    if folder.name=="2129_stocked-hold":
        result["example"] = halves[0]["example"]+halves[1]["example"]
        for i,item in enumerate(result["example"][2:]):
            if (item[str(a)]["sent"]["bilateral"]!=control["example"]["trades"]["out"][i]
                    or item[str(b)]["sent"]["bilateral"]!=control["example"]["trades"]["back"][i]):
                raise ValueError("Preselected shipment changed")
    return dict(**result,replays=[h["proof"] for h in halves])


def flatten(cases):
    for key,report in cases.items():
        for role, result in report["roles"].items():
            for kind, test in result["tests"].items():
                for end, row in test["results"].items():
                    yield dict(trial=key,role=role,conditioning=kind,outcome=end,
                               **{k:v for k,v in test.items() if k!="results"},**row)


def run(runs, tmp, root):
    if priority()!=64:
        raise ValueError("Use Idle priority")
    origin = root/"price_relationships.json"
    previous = json.loads(origin.read_bytes())["cases"]
    cache = root/"price_customer_match"
    cache.mkdir(exist_ok=True)
    inputs = dict(relation=digest(origin),script=digest(Path(__file__)))
    cases = {}
    for seed in (2129,2131):
        for arm in ("buffer","stocked"):
            tag=f"{seed}_{arm}-hold"
            fn = cache/(tag+".json")
            if fn.is_file():
                q = json.loads(fn.read_bytes())
                if q["inputs"]!=inputs or q["key"]!=tag:
                    raise ValueError("Stale trial; do not merge")
                result = q["result"]
            else:
                result = analyze(runs/"price_ten"/tag,runs/"price_relationships"/tag,
                                 tmp,root,previous[tag])
                _atomic_write_json(fn,dict(inputs=inputs,key=tag,result=result))
            cases[tag]=result
            print(tag,result["pool"],result["roles"]["onward"]["check"],flush=True)
    table = root/"price_customer_match.csv"
    rows = list(flatten(cases))
    with table.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _atomic_write_json(root/"price_customer_match.json",dict(cases=cases,inputs=inputs,table=digest(table)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.runs,args.tmp,args.results)
