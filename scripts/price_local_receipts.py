"""Read-only reconstruction of barter legs and payment bounds for the 3,000-step R trial.

No provenance identifier enters the simulation. Bounds restart empty every ten
steps: only the initiator's stock acquisitions inside that block are tagged.
"""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.analytics import _good_metric_arrays, _score_concentration_and_rare_share
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from emergent_money.state import ROLE_RETAILER
from scripts.acceptance_history import digest
from scripts.audit_price_search import step
from scripts.benchmark_price_search import check_live, priority
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config, verify_checkpoint
from scripts.price_scale_panel import load
from scripts.price_verified import read, check_copy, ENDPOINTS
from scripts.run_price_assortment import payment_detail

SCORES = dict(monetary_score="rare_goods_monetary_share",
              value_weighted_monetary_score="value_weighted_rare_goods_monetary_share",
              exchange_media_score="rare_goods_exchange_media_share")
ADDITIONAL = ("relative_tce_loss","relative_trade_flow","relative_stock","network_circulation_breadth",
              "merchant_inventory_inflow_total","merchant_inventory_inflow_value_total","stock_total",
              "recent_purchase_total","recent_sales_total","purchase_breadth","turnover_balance")
DATES = (100,150,200,250,300,400,450,490,500,600,700,800,900,1000,2000,3000)
AUDITS = (101,201,251,501,1001,2001)
FILES = ("scripts/price_local_receipts.py","scripts/audit_price_search.py","scripts/price_verified.py",
         "scripts/run_price_assortment.py","scripts/measure_price_cycles.py","scripts/mature_capture.py",
         "src/emergent_money/analytics.py","scripts/price_scale_panel.py","scripts/trace_inventory_choices.py",
         "src/emergent_money/legacy_cycle.py","scripts/trace_inventory_circulation.py")


def add(index, weights, n):
    return np.bincount(index, weights=weights, minlength=n).astype(np.float64, copy=False)


def distinct_payments(a, b, x, y, n, m):
    """Count customers who pay more than one peer AND buy more than one good using y."""
    key = a*m+y
    agents = np.unique(key)
    def many(k, size):
        qty = np.unique(key*size+k)//size
        return np.bincount(qty, minlength=n*m)[agents] >= 2
    goods, peers = many(x,m),many(b,n)
    return dict(pay_multiple_peers=add(agents[peers]%m,None,m),
                pay_both=add(agents[peers & goods]%m,None,m),
                pay_distinct=add(agents[goods]%m,None,m))


def colour(start, target, closing, spoil, old, inbound, pre_sent, payment, got, other_sent):
    """Interval of tagged stock before direct payments, and after the last trade.

    All quantities have shape (persons,goods). Pre-turn receipts are untagged.
    No production or own inventory trades between stock use and direct purchases.
    For the closing lower bound, even earlier issues may absorb later purchases.
    """
    lo, hi = old
    if np.any(lo>hi) or np.any(lo<0) or np.any(hi>start):
        raise ValueError("Invalid carried interval")
    opening = start+inbound-pre_sent
    slack = 1.e-7 + 1.e-10*(start+inbound+pre_sent+payment+other_sent+got+closing+spoil)
    used = np.minimum(np.maximum(opening,0.), target)
    free = np.maximum(opening-used,0.)
    if np.any(opening < -slack) or np.any(payment > free+slack):
        raise ValueError("Purchase used stock not yet on hand")
    before_lo = np.maximum(0.,lo-pre_sent-used-slack)
    before_hi = np.minimum(hi,free+slack)
    needs_old = np.maximum(0.,payment-inbound-slack)
    forced = np.maximum(0.,payment+before_lo-free-slack)
    possible = np.minimum(before_hi,payment)
    if np.any(forced>needs_old+slack) or np.any(forced>possible+slack):
        raise ValueError("Impossible acquisition attribution")
    # Upper and lower bounds on one day need not use the same allocation.
    # end_agent_period_internal deducts the unrounded f64 loss but publishes f32.
    # Only this term receives its own half-ULP allowance, never a payment or a trade.
    spoil_max = spoil.astype(np.float64)+0.5*np.spacing(spoil).astype(np.float64)
    left_lo = np.maximum(0.,before_lo-payment)+got-other_sent-spoil_max-slack
    left_hi = np.minimum(before_hi,np.maximum(free-payment,0.)+slack)+got
    if np.any(left_lo>closing+slack) or np.any(left_lo>left_hi+slack):
        raise ValueError("Receipts disappeared outside the observed account")
    future = (np.clip(left_lo,0.,closing),np.minimum(left_hi,closing))
    return (needs_old,forced,possible),future


def bounds(t, start, target, end, spoil, ask, old):
    n,m = start.shape
    a,b,x,y = (t[k].astype(np.int64) for k in ("actor","peer","x","y"))
    pre = a < b
    own = ~t["inventory"]
    def cells(person, good, field, select):
        return add((person*m+good)[select], t[field][select], n*m).reshape(n,m)
    inbound = cells(b,y,"y_net",pre)
    pre_sent = cells(b,x,"x_gross",pre)
    payment = cells(a,y,"y_gross",own)
    got = cells(a,x,"x_net",~own)
    sent = cells(a,y,"y_gross",~own)+cells(b,x,"x_gross",~pre)
    ranges, future = colour(start,target,end,spoil,old,inbound,pre_sent,payment,got,sent)
    sums = {}
    for key, q in zip(("prior","tag_min","tag_max","paid"),(*ranges,payment),strict=True):
        sums[key] = q.sum(axis=0)
        sums[key+"_value"] = (q*ask).sum(axis=0)
        sums[key+"_people"] = (q>0).sum(axis=0)
    return sums, future


def physical(t, ask, role, base):
    """x goes to the actor, y to the peer. Neither is generically the payment."""
    n,m = ask.shape
    a,b,x,y = (t[k].astype(np.int64) for k in ("actor","peer","x","y"))
    own = ~t["inventory"]
    if (t["inventory"].dtype!=bool or role.shape!=ask.shape or np.any(a==b) or np.any(x==y)
            or np.any(a[1:]<a[:-1]) or any(np.any(k<0) or np.any(k>=limit)
                for k,limit in ((a,n),(b,n),(x,m),(y,m)))):
        raise ValueError("Invalid serial transaction")
    for leg in ("x","y"):
        net,gross = t[leg+"_net"],t[leg+"_gross"]
        if np.any(net<=0) or np.any(net>gross) or not np.isfinite(net).all() or not np.isfinite(gross).all():
            raise ValueError("Invalid leg loss")
    rare,summary,detail = payment_detail(t, ask, base)
    result = {k:np.asarray(v,dtype=float) for k,v in detail.items()}
    for key, index, weights, mask in (
            ("pay",y,t["y_net"],own), ("direct",x,t["x_net"],own),
            ("active",x,t["x_net"],~own), ("change",y,t["y_net"],~own),
            ("chosen_retail",x,t["x_net"],~own & (role[a,x]==ROLE_RETAILER)),
            ("pay_retail",y,t["y_net"],own & (role[a,y]==ROLE_RETAILER))):
        result[key] = add(index[mask],None,m)
        result[key+"_net"] = add(index[mask],weights[mask],m)
    result["leg_loss"] = add(x,t["x_gross"]-t["x_net"],m)+add(y,t["y_gross"]-t["y_net"],m)
    result["pay_loss"] = add(y[own],(t["y_gross"]-t["y_net"])[own],m)
    result.update(distinct_payments(a[own],b[own],x[own],y[own],n,m))
    if (not np.array_equal(result.pop("pay_distinct"),result["pay_diverse"])
            or result["pay"][rare].sum()!=summary["rare_consume"]):
        raise ValueError("Purchase breadth disagreement")
    return result


def compare_scores(g, published, mask):
    if not np.array_equal(g["is_rare"],mask):
        raise ValueError("Non-comparable rare group")
    values = {}
    for key, name in SCORES.items():
        score = g[key]
        if _score_concentration_and_rare_share(score, mask)[1] != published[name]:
            raise ValueError(f"{key} does not match the published share")
        values[key] = score
    return values


def validate(values, logs):
    n = len(logs)
    m = values["pay"].shape[1]
    if any(v.shape!=(n,m) or not np.isfinite(v).all() or np.any(v<0) for v in values.values()):
        raise ValueError("Invalid or incomplete observation")
    def metric(k):
        return np.array([r[k] for r in logs])
    pay,active = values["pay"],values["active"]
    np.testing.assert_array_equal((pay+active).sum(axis=1),metric("accepted_trade_count"))
    for left,right in ((pay,values["direct"]), (active,values["change"])):
        np.testing.assert_array_equal(left.sum(axis=1),right.sum(axis=1))
    np.testing.assert_allclose((values["direct_net"]+values["active_net"]).sum(axis=1),
                               metric("accepted_trade_volume"),rtol=1.e-10,atol=1.e-7)
    np.testing.assert_allclose((values["active_net"]+values["pay_net"]+values["change_net"]).sum(axis=1),
                               metric("inventory_trade_volume"),rtol=1.e-10,atol=1.e-7)
    np.testing.assert_array_equal(values["paid_people"],values["pay_people"])
    np.testing.assert_allclose(values["paid_value"],values["pay_value"],rtol=1.e-10,atol=1.e-7)
    np.testing.assert_allclose(values["paid"],values["pay_net"]+values["pay_loss"],rtol=1.e-10,atol=1.e-7)
    for lower,upper in (("pay_both","pay_multiple_peers"),("pay_both","pay_diverse"),
                        ("pay_multiple_peers","pay_people"),("pay_diverse","pay_people"),
                        ("pay_people","pay"),("chosen_retail","active"),("pay_retail","pay"),
                        ("tag_min","tag_max"),("tag_min","prior"),("tag_max","paid"),
                        ("prior","paid"),("pay_loss","leg_loss")):
        if np.any(values[lower] > values[upper]+1.e-7):
            raise ValueError(f"Bad payment coverage: {lower} > {upper}")
    for key,name in SCORES.items():
        a = values[key]
        shares = np.array([_score_concentration_and_rare_share(row,np.arange(m)<(m+3)//4)[1]
                           for row in a])
        np.testing.assert_array_equal(shares,metric(name))


def observe(e, tick, old, log, audit):
    before = e.state
    initial,ask,role = before.stock.copy(),before.sales_price.copy(),before.role.copy()
    if tick%10==1:
        old = np.zeros_like(initial),np.zeros_like(initial)
    e._inventory_choice_stride = 1_000_000
    e._inventory_trades = None
    e._trace_price_attempts = False
    if audit is not None:
        snap, rows = step(e,"optimized",8)
        code = hashlib.sha256(memoryview(rows).cast("B")).hexdigest()
        if (len(rows)!=audit["attempts"] or audit["trace"]!=code or tick!=audit["step"]
                or audit["accepted"]!=log["accepted_trade_count"]):
            raise ValueError(f"{tick}: first different trace")
        e._price_attempts = None
        e._trace_price_attempts = False
        del rows
    else:
        snap = e.step()
    detail = e._native_basket_execution
    if (e.cycle!=tick or detail["rayon_workers"]!=8 or detail["selected"]!="optimized" or not check_live(e)
            or not np.all(e.state.friend_id>=0)):
        raise ValueError(f"{tick}: incomplete coverage")
    seen = _metrics_payload(snap,e)
    if seen!=log or e._inventory_trades is None or len(log)!=78:
        raise ValueError(f"{tick}: mismatch {[k for k in log if log[k]!=seen.get(k)]}")
    t = as_trades(e)
    e._inventory_trades = None
    state = e.state
    g = _good_metric_arrays(state,e.backend,include_local_diagnostics=False)
    base = g["base_need"]
    n,m = initial.shape
    if (n!=10000 or m!=100 or len(t)!=log["accepted_trade_count"]
            or not np.array_equal(base,np.arange(1,m+1)**2)
            or initial.dtype!=np.float64 or state.market.periodic_tce_cost.dtype!=np.float64):
        raise ValueError(f"{tick}: wrong stock or trade data")
    result = compare_scores(g,log,np.arange(m)<25)
    result.update({k:g[k] for k in ADDITIONAL})
    result.update(physical(t,ask,role,base))
    np.testing.assert_allclose(result["leg_loss"],state.market.periodic_tce_cost,rtol=1.e-10,atol=1.e-7)
    need = state.base_need+(state.needs_level[:,None]-np.float32(1)).clip(min=0)*state.market.previous_elastic_need
    small = state.needs_level < np.float32(e.config.small_needs_increase)
    need[small] = state.base_need[small]
    more, future = bounds(t,initial,need,state.stock,state.spoilage,ask,old)
    result.update(more)
    validate({k:v[None,:] for k,v in result.items()},[log])
    return result,future


def history(root):
    stamp = root/"price_verified_3000.json"
    d = read(stamp)
    cfg = scaled_config(2039,"retail",10000,100,100)
    main = root/"price_target_fast_3000.json"
    if (priority()!=64 or d["last"]!=3000 or digest(main)!=d["sources"][main.name]
            or d["script"]!=digest(Path(__file__).with_name("price_verified.py"))
            or d["native"]!=digest(native_binary_path()) or os.environ.get("EM_PRICE_LIVE")!="1"):
        raise ValueError("Wrong reference or worker")
    current,logs,times = load(main)
    if (current["periods"]!=3000 or current["native"]!=d["native"]
            or any(t["known"]!=100 for t in times[100:])):
        raise ValueError("Different simulation")
    folder = Path(current["directory"])
    audits = {a["step"]:a for a in d["audits"] if a["timed"]}
    if tuple(audits)!=AUDITS:
        raise ValueError("Wrong audit dates")
    cases = {}
    for last in ENDPOINTS:
        file = root/f"price_target_fast_{last}.json"
        proof = root/f"price_target_material_{last}.json"
        for p in (file,proof):
            if d["sources"][p.name]!=digest(p):
                raise ValueError(f"{p}: unknown source")
        cases[last] = read(file)
        for earlier in read(proof)["panels"]:
            if earlier["start"] in DATES:
                point = folder/f'state_{earlier["start"]}'
                if digest(point/"checkpoint_latest.npz")!=earlier["source_sha256"]:
                    raise ValueError(f"{point}: wrong start")
    inputs = dict(native=d["native"],verified=digest(stamp),data=digest(main),
                  methods={k:digest(Path(k)) for k in FILES})
    return cfg,folder,logs,audits,cases,inputs


def check_matrix(data, logs, first):
    validate(data,logs)
    if not np.all(data["tag_max"][(-first)%10::10]==0):
        raise ValueError("Block acquired before first own turn")


def read_archive(path, inputs, logs, label):
    meta = read(path.with_suffix(".json"))
    if (meta["inputs"]!=inputs or digest(path)!=meta["file"] or meta["dates"]!=label
            or meta["attempts"]!=sum(r["proposed_trade_count"] for r in logs)
            or meta["settled"]!=sum(r["accepted_trade_count"] for r in logs)):
        raise ValueError(f"{path}: partial or stale")
    with np.load(path,allow_pickle=False) as archive:
        data = {k:archive[k] for k in archive.files}
    if (meta["fields"]!=sorted(data) or meta["arrays"]!=71 or meta["days"]!=len(logs)
            or meta["checks"]!=[k for k in AUDITS if label[0]<k<=label[1]]):
        raise ValueError(f"{path}: changed schema or coverage")
    check_matrix(data,logs,label[0])
    return data,meta


def save_archive(output,inputs,logs,label,data,arrays):
    check_matrix(data,logs,label[0])
    if arrays!=71:
        raise ValueError("Missing state fields")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        file = Path(temp)/output.name
        np.savez_compressed(file,**data)
        meta = dict(inputs=inputs,file=digest(file),fields=sorted(data),arrays=arrays,
                    checks=[k for k in AUDITS if label[0]<k<=label[1]],dates=label,days=len(logs),
                    attempts=sum(r["proposed_trade_count"] for r in logs),
                    settled=sum(r["accepted_trade_count"] for r in logs))
        _atomic_write_json(file.with_suffix(".json"),meta)
        stored,_ = read_archive(file,inputs,logs,label)
        if any(not np.array_equal(v,stored[k]) for k,v in data.items()):
            raise ValueError("Archive round-trip failed")
        if output.exists() or output.with_suffix(".json").exists():
            raise FileExistsError(output)
        file.rename(output)
        file.with_suffix(".json").rename(output.with_suffix(".json"))
    return meta


def segment(folder,logs,first,last,audits,cfg,smoke):
    e = load_checkpoint(folder/f"state_{first}")
    if e.cycle!=first or e.config!=cfg:
        raise ValueError("Changed initial conditions")
    collected = {}
    old = None
    for tick in range(first+1,last+1):
        today,old = observe(e,tick,old,logs[tick-first-1],audits.get(tick))
        if not collected:
            collected = {k:np.empty((len(logs),cfg.goods),dtype=float) for k in today}
        if today.keys()!=collected.keys():
            raise ValueError("Observation schema changed")
        for k,r in today.items():
            collected[k][tick-first-1] = r
        if not tick%25 or smoke:
            print(tick,"checked",int(today["pay"].sum()),round(today["tag_min"].sum(),2),flush=True)
        if smoke and tick==first+smoke:
            return None, None
    return collected,verify_checkpoint(e,folder/f"state_{last}")


def run(root, stop, smoke=0):
    cfg,folder,logs,audits,cases,sources = history(root)
    dest = root/"price_local_receipts"
    dest.mkdir(exist_ok=True,parents=True)
    records = []
    for first,last in zip(DATES,DATES[1:]):
        if first>=stop:
            break
        item = dest/f"{first}_{last}.npz"
        label = [first,last]
        states = {}
        for i in label:
            location = folder/f"state_{i}"
            if i in cases:
                check_copy(location,cases[i])
            states[str(i)] = {ext:digest(location/f"checkpoint_latest.{ext}") for ext in ("json","npz")}
        inputs = dict(**sources,states=states)
        batch = logs[first:last]
        if not smoke and (item.exists() or item.with_suffix(".json").exists()):
            _,entry = read_archive(item,inputs,batch,label)
        else:
            data,arrays = segment(folder,batch,first,last,audits,cfg,smoke)
            if smoke:
                return
            entry = save_archive(item,inputs,batch,label,data,arrays)
        records.append(dict(name=item.name,sha=digest(item.with_suffix(".json")),
                            settled=entry["settled"],attempts=entry["attempts"]))
        print(f"{first} -> {last}: verified",flush=True)
    if stop==3000:
        _atomic_write_json(dest/"complete.json",dict(sources=sources,archives=records,
                           settled=sum(x["settled"] for x in records),attempts=sum(x["attempts"] for x in records)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--stop",type=int,choices=DATES[1:],default=3000)
    p.add_argument("--smoke",type=int,choices=range(1,11),default=0)
    opt = p.parse_args()
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    os.environ.pop("EM_PROFILE_BASKET",None)
    with AwakeGuard():
        run(opt.results,opt.stop,opt.smoke)
