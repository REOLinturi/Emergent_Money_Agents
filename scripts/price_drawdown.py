"""Audit continued purchases and stock drawdowns on previously observed distribution links."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.consumption_metrics import actual_basket
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import verify_checkpoint
from scripts.price_material_audit import allocation, flows, EPS
from scripts.price_customer_match import observe, customer_pool
from scripts.price_relationships import (N, M, LENGTH, END, EXAMPLE, pack, start, advance, overlap)
from scripts.price_sale_days import verify


def transfers(t,n,m):
    """Both barter legs. Seller loses gross, receiver obtains net, no second TCE debit."""
    actor,peer,x,y = (t[k].astype(np.int64) for k in ("actor","peer","x","y"))
    if (np.any(actor==peer) or np.any(x==y) or any(np.any(a<0) or np.any(a>=limit)
          for a,limit in ((actor,n),(peer,n),(x,m),(y,m)))):
        raise ValueError("Invalid leg")
    seller = np.concatenate((actor,peer))
    buyer = np.concatenate((peer,actor))
    good = np.concatenate((y,x))
    gross = np.concatenate((t["y_gross"],t["x_gross"])).astype(float)
    net = np.concatenate((t["y_net"],t["x_net"])).astype(float)
    if np.any(gross<net) or np.any(net<=0) or not np.isfinite([net,gross]).all():
        raise ValueError("Invalid payment or net receipt")
    def add(person, amounts):
        return np.bincount(person*m+good,weights=amounts,minlength=n*m).reshape(n,m)
    return dict(incoming=add(buyer, net), outgoing=add(seller, gross),
                friction=add(seller, gross-net)),pack(good,seller,buyer,n)


def physical_use(initial, skill, target, base, trades, budget):
    """Trace baseline-first material consumption without subtracting two large f32 needs."""
    _, opened = flows(initial,trades)
    from_stock = np.minimum(opened,target)
    remaining = target-from_stock.astype(np.float32)
    direct = np.zeros_like(initial)
    own = ~trades["inventory"]
    pos = (trades["actor"][own],trades["x"][own])
    net = trades["x_net"][own]
    np.add.at(direct,pos,net)
    np.subtract.at(remaining,pos,net.astype(np.float32))
    np.maximum(remaining,0.,out=remaining)
    production = allocation(remaining,base,target,np.maximum(skill,EPS),np.float32(budget),True)[0]
    return from_stock + direct + production


def booking_error(f, booked, target, base):
    diff = np.abs(f["consumption"]-booked)
    tolerance = 1.e-5+2.e-6*(f["production"]+f["spoilage"]+booked)
    reported = booked < .99*base
    physical = f["consumption"] < .99*base
    # Compare also to the prior study's separate tolerance for the rounded accounting output.
    if not np.all(diff <= 1.e-5+2.e-6*(f["production"]+f["spoilage"])+3.e-6*target):
        raise ValueError("Higher than expected error in the f32 accounting report")
    return dict(affected=int((diff>tolerance).sum()),maximum=float(diff.max()),
                floor_switch=int((physical!=reported).sum()),
                failed=int(physical.any(axis=1).sum()),shortage=float((base-f["consumption"]).clip(min=0).sum()))


def balance(old, new, f):
    """Bound each cell's accounting discrepancy, not just the economy-wide sum."""
    work = f["production"]
    spoil = f["spoilage"]
    observed = old+work+f["incoming"]-f["outgoing"]-spoil-new
    discrepancy = np.abs(observed-f["consumption"])
    limit = 1.e-5+2.e-6*(work+spoil+f["consumption"])
    if (old.shape!=new.shape or (old<0).any() or (new<0).any()
            or any(v.shape!=old.shape or np.any(v<0) or not np.isfinite(v).all() for v in f.values())
            or not np.isfinite(discrepancy).all() or np.any(discrepancy>limit)):
        raise ValueError("Unbalanced physical account")
    return float((discrepancy/limit).max())


def reasons(keys,n,flows,received):
    """One result per historical link; any directed transfer, not necessarily fresh."""
    g,seller,buyer = keys//(n*n),keys//n%n,keys%n
    if (keys.ndim!=1 or np.any(keys[1:]<=keys[:-1]) or received.shape!=keys.shape
            or received.dtype!=bool or np.any(seller==buyer)):
        raise ValueError("Invalid set of links")
    buying = flows["incoming"][buyer,g]>0
    sending = flows["outgoing"][seller,g]>0
    if np.any(received & ~(buying & sending)):
        raise ValueError("Unobserved pair flow")
    flags = dict(same=received,others=buying & sending & ~received,
                 buyer_pause=~buying & sending,seller_pause=buying & ~sending,both_pause=~buying & ~sending)
    if not np.all(np.stack(list(flags.values())).sum(axis=0)==1):
        raise ValueError("Overlapping reasons")
    return {k:int(v.sum()) for k,v in flags.items()}


def totals(data, flag):
    return dict(count=int(flag.sum()),**{k:float(v[flag].sum()) for k,v in data.items()})


def receipt_profile(keys, initial, before_limit, final, flows):
    """Count a recipient only once per product. A stock limit is not a hard order cap."""
    n = len(initial)
    code = np.unique((keys//(n*n))*n+keys%n)
    i = code%n,code//n
    data = dict(start=initial[i], limit=before_limit[i], end=final[i], **{k:v[i] for k,v in flows.items()})
    incoming, gross, output = (data[k] for k in ("incoming","outgoing","production"))
    data["minimum_stock_sent"] = np.maximum(0.,gross-incoming-output)
    high = data["start"]>data["limit"]
    draw = data["start"]>data["end"]
    if np.any(data["minimum_stock_sent"]>data["start"]+1.e-3+3.e-6*output):
        raise ValueError("Old stock cannot fund this transfer")
    paused = incoming==0.
    sells = gross>0.
    all_rows = np.ones_like(draw)
    flags = dict(all=all_rows,pause=paused,send=sells,still_sends=paused&sells,
                 draws=draw,pause_draw=paused&draw,pause_send_draw=paused&sells&draw,
                 funded=paused&sells&(data["minimum_stock_sent"]>0.))
    return {k:{name:totals(data, selected & flag) for name,flag in flags.items()}
            for k,selected in (("all",all_rows),("above",high),("other",~high))}


def witness(person, g, initial, limit, now, flows, days):
    i = person,g
    gross = float(flows["outgoing"][i])
    net = gross-float(flows["friction"][i])
    minimum = max(0.,gross-float(flows["incoming"][i])-float(flows["production"][i]))
    return dict(start=float(initial[i]), limit=float(limit[i]), end=float(now.stock[i]),
                final_limit=float(now.stock_limit[i]), net_sent=net, minimum_stock_sent=minimum,
                **{k:float(v[i]) for k,v in flows.items()}, days=days)


def period(e, dest, first, keys, logs, signature, example):
    if e.cycle != first-1 or len(logs)!=LENGTH:
        raise ValueError("Missing range")
    g, a, b = EXAMPLE
    days = {str(k):[] for k in (a,b)}
    stock, limit = e.state.stock.copy(),e.state.stock_limit.copy()
    previous = stock.copy()
    sent = np.zeros(len(keys),bool)
    largest = 0.
    sums = {}
    diagnostics = []
    for tick in range(first, first+LENGTH):
        skill = e.state.efficiency.copy()
        t,p,z = advance(e,tick)
        if logs[tick-first]!=dict(cycle=tick,metrics=p,decisions=z):
            raise ValueError(f"Different journal at {tick}")
        signature.update(json.dumps([p,z],sort_keys=True,allow_nan=False).encode())
        f,directions = transfers(t,N,M)
        pos = np.searchsorted(keys,directions)
        valid = pos<len(keys)
        slot = pos[valid]
        sent[slot[keys[slot]==directions[valid]]] = True
        target,booked = actual_basket(e.state,e.backend,e.config)
        consumed = physical_use(previous,skill,target,e.state.base_need,t,e.config.cycle_time_budget)
        f.update(consumption=consumed,production=e.state.produced_this_period.astype(float),
                 spoilage=e.state.spoilage.astype(float))
        largest = max(largest,balance(previous,e.state.stock,f))
        diagnostics.append(booking_error(f,booked,target,e.state.base_need))
        for k,q in f.items():
            if k not in sums:
                sums[k] = np.zeros_like(stock)
            sums[k] += q
        if example:
            for person in (a,b):
                i = person,g
                days[str(person)].append(dict(cycle=tick,opening=float(previous[i]),
                    closing=float(e.state.stock[i]),limit=float(e.state.stock_limit[i]),
                    **{k:float(v[i]) for k,v in f.items()}))
        previous[:] = e.state.stock
    checkpoint = dest/f"state_{e.cycle}"
    fields = verify_checkpoint(e,checkpoint)
    proof = dict(fields=fields,hashes={k:digest(checkpoint/f"checkpoint_latest.{k}")for k in ("json","npz")})
    result = dict(first=first,last=e.cycle,reason=reasons(keys,N,sums,sent),book_check=diagnostics,
                  buyers=receipt_profile(keys,stock,limit,e.state.stock,sums),bound=largest,state=proof)
    if example:
        result["example"] = {str(h):witness(h,g,stock,limit,e.state,sums,days[str(h)]) for h in (a,b)}
    return result,sent


def study(tag, runs, tmp, root, reference, historical):
    folder = runs/"price_ten"/tag
    dest = runs/"price_relationships"/tag
    _, verified = verify(folder,root,tmp)
    later = reference["later"]
    if (verified!=reference["inputs"]["stamp"] or digest(dest/"observations.json")!=later["journal"]
            or json.loads((dest/"results.json").read_bytes())!=reference):
        raise ValueError("Wrong relationship study")
    with tempfile.TemporaryDirectory(dir=tmp) as staging:
        before = observe(start(folder/"state_450",450),tmp,Path(staging),reference["early"],folder/"state_500")
    keys = overlap(*before["schedules"]["onward"],3)
    comparison = historical["roles"]["onward"]["check"]
    if (before["proof"]!=historical["replays"][0] or len(keys)!=comparison["origin"]
            or len(customer_pool(*before["raw"])[0])!=historical["pool"]):
        raise ValueError("Changed historical relationships")
    del before
    e = start(folder/"state_500",500)
    if e.config.experimental_consumption_rule!="baseline":
        raise ValueError("Actual basket not protected")
    logs = json.loads((dest/"observations.json").read_bytes())["rows"]
    signature = hashlib.sha256()
    segments = []
    sent = []
    if len(logs)!=2*LENGTH:
        raise ValueError("Expected 50 follow-up periods")
    example = "example" in historical
    for i in (0,1):
        segment, flow = period(e,dest,END+i*LENGTH+1,keys,logs[i*LENGTH:(i+1)*LENGTH],signature,example)
        sent.append(flow)
        if segment["state"]!=later["states"][str(e.cycle)]:
            raise ValueError("Different checkpoint")
        if example:
            for person,x in segment["example"].items():
                prev = historical["example"][2+i][person]
                np.testing.assert_allclose([x["net_sent"],x["incoming"]],
                    [prev["sent"]["net"],prev["received"]["net"]],rtol=1.e-10,atol=1.e-6)
        segments.append(segment)
        print(tag, e.cycle, segment["reason"],flush=True)
    if signature.hexdigest()!=later["metrics"]["decisions"] or int((sent[0]&sent[1]).sum())!=comparison["same_sale"]:
        raise ValueError("Changed transfers or daily decisions")
    return dict(links=len(keys),panels=segments,
                attempts=sum(x["attempts"] for x in historical["replays"]),
                trades=sum(x["trades"] for x in historical["replays"]))


def run(runs, root, tmp):
    if priority()!=64:
        raise ValueError("Use Idle priority")
    origin = root/"price_relationships.json"
    old = root/"price_customer_match.json"
    matches = json.loads(old.read_bytes())
    if (matches["inputs"]!=dict(relation=digest(origin),
            script=digest(Path(__file__).with_name("price_customer_match.py")))
            or matches["table"]!=digest(old.with_suffix(".csv"))):
        raise ValueError("Different customer data")
    refs = json.loads(origin.read_bytes())["cases"]
    if set(refs)!=set(matches["cases"]) or len(refs)!=4:
        raise ValueError("Missing or repeated histories")
    sources = {k:digest(Path(__file__).with_name(k)) for k in (
        Path(__file__).name,"price_relationships.py","price_customer_match.py","price_sale_days.py",
        "price_material_audit.py")}
    result = dict(customers=digest(old),methods=sources)
    cache = root/"price_drawdown_physical"
    cache.mkdir(exist_ok=True)
    cases = {}
    for key, data in refs.items():
        path = cache/f"{key}.json"
        if path.is_file():
            record = json.loads(path.read_bytes())
            if record["key"]!=key or record["inputs"]!=result:
                raise ValueError("Stale drawdown measurements")
            cases[key] = record["study"]
        else:
            cases[key] = study(key,runs,tmp,root,data,matches["cases"][key])
            _atomic_write_json(path,dict(key=key,inputs=result,study=cases[key]))
    _atomic_write_json(root/"price_drawdown.json",dict(**result,cases=cases))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.runs,args.results,args.tmp)
