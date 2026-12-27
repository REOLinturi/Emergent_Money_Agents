"""Local changes in payment use; a score share and a count share answer different questions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_local_cycles import inputs, evaluate, periodize, reversals
from scripts.price_local_receipts import DATES, FILES, SCORES, read_archive
from scripts.price_verified import read

KEY = "living_standard_median"
BANDS = {"rare":(0,25), "common":(25,100), "first4":(0,4), "g0":(0,1)}
RANGES = ((101,500),(501,1000),(1001,2000),(2001,3000),(101,3000))
NO_FRICTION = "no_friction_weight"
ITEMS = tuple(SCORES)+(NO_FRICTION,"pay","pay_value","pay_people","pay_both","pay_retail",
    "active","chosen_retail","change","direct","base_paid","base_received","base_inventory",
    "base_loss","base_pay_loss","prior_value","tag_min_value","tag_max_value",
    "base_initiated","base_direct","base_retail","base_stock","merchant_inventory_inflow_value_total")
PROP = {
    "multi_good":("pay_diverse","pay_people"), "multi_peer":("pay_multiple_peers","pay_people"),
    "both":("pay_both","pay_people"), "variety":("pay_pairs","pay_people"),
    "merchant":("chosen_retail","active"), "retailer_out":("pay_retail","pay"),
    "spend_prior":("prior_value","pay_value"), "spend_low":("tag_min_value","pay_value"),
    "spend_high":("tag_max_value","pay_value"), "friction":("base_pay_loss","base_paid"),
    "in_storage":("base_inventory","base_received"), "initiated":("base_initiated","base_received"),
    "active_flow":("active","direct"), "friction_all":("base_loss","base_sent")
}
PAIRS = (("peak","bottom"),("bottom","rebound"),("peak","rebound"))


def observations(root):
    """Align the verified trajectory, original metrics, daily fields and outcome-blind turns."""
    dest = root/"price_local_receipts"
    info = read(dest/"complete.json")
    proof = root/"price_verified_3000.json"
    original = root/"price_target_fast_3000.json"
    start = read(original)
    expected = dict(native=read(proof)["native"], verified=digest(proof), data=digest(original),
                    methods={k:digest(Path(k)) for k in FILES})
    if (expected!=info["sources"] or start["native"]!=expected["native"]
            or read(proof)["sources"][original.name]!=expected["data"]):
        raise ValueError("Wrong provenance or sources")
    name = Path(start["directory"])/"metrics.jsonl"
    if digest(name)!=start["metrics_sha256"]:
        raise ValueError("Changed original metrics")
    import json
    logs = list(map(json.loads,name.read_bytes().splitlines()))
    if len(logs)!=3000 or [r["cycle"] for r in logs]!=list(range(1,3001)):
        raise ValueError("Incomplete history")
    rows = []
    counts = dict(settled=0,attempts=0)
    prior = None
    for (a,b),entry in zip(zip(DATES,DATES[1:]),info["archives"],strict=True):
        file = dest/f"{a}_{b}.npz"
        stamp = file.with_suffix(".json")
        if entry["name"]!=file.name or digest(stamp)!=entry["sha"]:
            raise ValueError("Missing or altered payment block")
        state = read(stamp)["inputs"]["states"]
        if (set(state)!={str(a),str(b)} or (prior is not None and prior!=state[str(a)])):
            raise ValueError("Noncontiguous state evidence")
        prior = state[str(b)]
        block,meta = read_archive(file,dict(**expected,states=state),logs[a:b],[a,b])
        if (rows and set(block)!=set(rows[0])) or block["pay"].shape!=(b-a,100):
            raise ValueError("Changed daily catalogue")
        rows.append(block)
        for k in counts:
            if meta[k]!=entry[k]:
                raise ValueError("Archived count changed")
            counts[k] += meta[k]
    if (any(counts[k]!=info[k] for k in counts)
            or prior!={"npz":start["state_sha256"],"json":start["meta_sha256"]}):
        raise ValueError("Incomplete receipts or different end")
    daily = {k:np.concatenate([v[k] for v in rows]) for k in rows[0]}
    data,refs = inputs(root)
    path = root/"price_local_cycles.json"
    turns = read(path)
    if (turns["inputs"]!=refs or digest(path.with_suffix(".csv"))!=turns["csv"]
            or turns["skip"]!=100 or turns["width"]!=10 or turns["offset"]!=0 or turns["cutoff"]!=.2):
        raise ValueError("Event selection changed")
    for k in (KEY,*SCORES.values()):
        np.testing.assert_array_equal(data[k],np.array([v[k] for v in logs]))
    main,other = evaluate(data)
    if main!=turns["primary"] or other!=turns["checks"] or main[KEY]["confirmed"]!=16:
        raise ValueError("The audit no longer matches the original event list")
    stamps = dict(receipts=digest(dest/"complete.json"),events=digest(path),
                  source=digest(proof),script=digest(Path(__file__)))
    return daily,data,main[KEY]["events"],counts,stamps


def extra_fields(q):
    """Use a common original per-good requirement, not a contemporaneous price."""
    m = q["pay"].shape[1]
    base = np.arange(1,m+1,dtype=float)**2
    received = q["active_net"]+q["pay_net"]+q["change_net"]+q["direct_net"]
    more = dict(base_received=received/base,base_sent=(received+q["leg_loss"])/base,
                base_paid=q["paid"]/base,base_pay_loss=q["pay_loss"]/base,
                base_direct=q["direct_net"]/base,base_loss=q["leg_loss"]/base,
                base_initiated=q["active_net"]/base,base_retail=q["chosen_retail_net"]/base,
                base_stock=q["stock_total"]/base,
                base_inventory=(q["active_net"]+q["pay_net"]+q["change_net"])/base)
    # Dividing a zero score by zero could silently invent circulation. Refuse that case.
    logs = np.log1p(q["relative_tce_loss"])
    if (np.any(logs<=0) or not np.isfinite(logs).all() or np.any(logs.max(axis=1)<=1.e-6)):
        raise ValueError("Need positive TCE salience for every product to strip this factor")
    more[NO_FRICTION] = q["exchange_media_score"]/(logs/logs.max(axis=1,keepdims=True))
    if np.any(more[NO_FRICTION]>1.+1.e-9):
        raise ValueError("Illegal reconstructed no-friction score")
    return {**q,**more}


def divide(a,b):
    if np.any(np.asarray(b)<=0):
        raise ValueError("Undefined change in a share")
    return a/b


def changes(early,late):
    """Hold the other basket at each endpoint in turn; attribute half of the interaction."""
    a,b,c,d = early[...,0],early[...,1],late[...,0],late[...,1]
    if np.any(early<0) or np.any(late<0) or early.shape!=late.shape or early.shape[-1]!=2:
        raise ValueError("Expected matched numerator and complement")
    before,after = divide(a,a+b),divide(c,c+d)
    new_a,old_a = divide(c,c+b),divide(a,a+d)
    rare = .5*((new_a-before)+(after-old_a))
    common = .5*((old_a-before)+(after-new_a))
    np.testing.assert_allclose(rare+common,after-before,rtol=0.,atol=1.e-13)
    return dict(share=after-before,rare_component=rare,common_component=common,
                rare=c-a,common=d-b)


def summarize(change):
    d = np.asarray(change)
    if d.ndim!=1 or not d.size or not np.isfinite(d).all():
        raise ValueError("No matching contrasts")
    return dict(n=len(d),up=int((d>0).sum()),down=int((d<0).sum()),zero=int((d==0).sum()),
                median=float(np.median(d)),mean=float(d.mean()),minimum=float(d.min()),maximum=float(d.max()))


def compare(pair, left, right, score):
    """For scores, the published quantity is an average of DAILY fractions, not a pooled share."""
    a,b = pair[left],pair[right]
    if a.ndim!=3 or not len(a) or a.shape!=b.shape:
        raise ValueError("Incomplete step comparison")
    pooled = changes(a.mean(axis=1),b.mean(axis=1))
    if score:
        delta = {k:v.mean(axis=1) for k,v in changes(a,b).items()}
        delta["alternative_share"] = pooled["share"]
    else:
        delta = pooled
        if np.all(a.sum(axis=2)>0) and np.all(b.sum(axis=2)>0):
            delta["alternative_share"] = (b[...,0]/b.sum(axis=2)-a[...,0]/a.sum(axis=2)).mean(axis=1)
    summary = {k:summarize(v) for k,v in delta.items()}
    growing = delta["share"]>0
    summary.update(share_up_rare_up=int((growing & (delta["rare"]>0)).sum()),
                   share_up_rare_not_up=int((growing & (delta["rare"]<=0)).sum()),
                   both_down=int(((delta["rare"]<0)&(delta["common"]<0)).sum()))
    return summary,delta


def matrix(values, size=25):
    """Retain the numerator and its complement for each day, not the group share alone."""
    return np.stack((values[:,:size].sum(axis=1),values[:,size:].sum(axis=1)),axis=1)


def window(x, width, offset):
    n = (len(x)-offset)//width
    if n<1 or offset<0 or offset>=width:
        raise ValueError("Invalid grid")
    return x[offset:offset+width*n].reshape(n,width,*x.shape[1:])


def section(data, a, b):
    """Per-day intensities; fractions of flows use sums over the specified window."""
    day = {k:x[a-101:b-100] for k,x in data.items()}
    if not day or len(day["pay"])!=b-a+1 or a<101 or b<a:
        raise ValueError("Unknown observation period")
    report = {}
    for band,(left,right) in BANDS.items():
        def units(k):
            return day[k][:,left:right].sum(axis=1)
        totals = {k:float(units(k).mean()) for k in ITEMS}
        fractions = {}
        for k in ITEMS:
            v = units(k)
            w = day[k].sum(axis=1)
            if np.any(w<=0):
                if k not in ("tag_min_value","tag_max_value") or w.sum()<=0:
                    raise ValueError(f"{k}: no basis for comparison")
            value = (divide(v,w).mean() if k in SCORES or k==NO_FRICTION else divide(v.sum(),w.sum()))
            fractions[k] = float(value)
        rates = {}
        for k,(num,den) in PROP.items():
            val = units(den).sum()
            rates[k] = None if val<=0 else float(units(num).sum()/val)
        report[band] = dict(totals=totals,shares=fractions,rates=rates)
    for k in ITEMS:
        if abs(report["rare"]["shares"][k]+report["common"]["shares"][k]-1)>1.e-10:
            raise ValueError("Inconsistent band shares")
    return report


def coverage(data, a, b):
    """Concentration and breadth across goods. Per-good averages retain the original catalogue."""
    cols = ("pay","pay_value","pay_both","pay_people","active","chosen_retail","direct",
            "pay_retail","paid","prior_value","tag_min_value","tag_max_value",
            "exchange_media_score",NO_FRICTION,"monetary_score","value_weighted_monetary_score",
            "base_initiated","base_received","base_loss","base_paid","base_pay_loss","network_circulation_breadth")
    prods = {k:data[k][a-101:b-100].mean(axis=0) for k in cols}
    events = prods["pay"]
    probabilities = divide(events,events.sum())
    top = np.argsort(-events,kind="stable")
    stats = dict(top10=top[:10].tolist(),effective_goods=float(1./np.square(probabilities).sum()),
                 largest=float(probabilities.max()),active=int(np.count_nonzero(events)))
    return stats,[dict(first=a,last=b,good=i,**{k:float(v[i]) for k,v in prods.items()}) for i in range(len(events))]


def grid_pairs(macro, metric, width, offset, cutoff):
    grid = periodize(macro,width,offset)
    events = [(p,b,r) for p,_,b,r in reversals(grid[metric],cutoff) if r is not None]
    if not events:
        raise ValueError(f"No corresponding {metric} events")
    return grid, np.asarray(events,dtype=int).T


def contrast(daily, events):
    dates = [[v[k]["last"] for v in events] for k in ("peak","bottom","rebound")]
    ends = np.array(dates)
    if (np.any(ends%10) or np.any(ends<110) or np.any(ends>3000) or np.any(np.diff(ends,axis=0)<=0)
            or np.any(ends[0,1:]<ends[2,:-1])):
        raise ValueError("Nonchronological windows")
    lookup = dict(zip(("peak","bottom","rebound"),ends//10-11,strict=True))
    points = {}
    for last in np.unique(ends):
        points[int(last)] = section(daily,int(last)-9,int(last))
    for k in SCORES:
        for j,key in enumerate(("peak","bottom","rebound")):
            for i,last in enumerate(ends[j]):
                expected = events[i][key][SCORES[k]]
                if abs(points[int(last)]["rare"]["shares"][k]-expected)>1.e-12:
                    raise ValueError("Wrong scoring day")
    allpairs = {}
    contrasts = []
    for p,q in PAIRS:
        group = {}
        rows = [dict(number=i+1,start=p,end=q,first_block=int(e[p]["last"]),last_block=int(e[q]["last"]))
                for i,e in enumerate(events)]
        for field in ITEMS:
            score = field in SCORES or field==NO_FRICTION
            agg,delta = compare(window(matrix(daily[field]),10,0),lookup[p],lookup[q],score)
            group[field] = agg
            for i,r in enumerate(rows):
                for key in ("share","rare_component","common_component","rare","common"):
                    r[f"{field}_{key}"] = float(delta[key][i])
                for band in ("rare","common"):
                    previous = points[r["first_block"]][band]
                    current = points[r["last_block"]][band]
                    change = current["shares"][field]-previous["shares"][field]
                    if abs(change-delta["share"][i]*(1 if band=="rare" else -1))>1.e-10:
                        raise ValueError("Contradictory share")
                    if abs(current["totals"][field]-previous["totals"][field]-delta[band][i])>1.e-5+1.e-10*abs(
                            previous["totals"][field]):
                        raise ValueError("Contradictory level")
        for band in BANDS:
            for rate in PROP:
                key = f"{band}_{rate}"
                series = {j:[points[int(i)][band]["rates"][rate] for i in dates]
                          for j,dates in ((p,[x[p]["last"] for x in events]),(q,[x[q]["last"] for x in events]))}
                if any(v is None for sub in series.values() for v in sub):
                    continue
                increments = np.asarray(series[q])-series[p]
                group[key] = summarize(increments)
                for i,r in enumerate(rows):
                    r[key] = float(increments[i])
        group["joint"] = {}
        for label in ("exchange_media_score",NO_FRICTION,"monetary_score","value_weighted_monetary_score"):
            yes = [r for r in rows if r[label+"_share"]>0]
            group["joint"][label] = dict(n=len(yes),**{
                k:sum(r[k]>0 for r in yes) for k in ("pay_share","pay_rare","pay_value_share","pay_value_rare",
                                "pay_people_rare","pay_both_rare","active_rare","chosen_retail_rare","direct_rare")})
        allpairs[f"{p}_{q}"] = group
        contrasts.extend(rows)
    return points,allpairs,contrasts


def consistency(macro,daily):
    """No ten-day acquisition labels in shifted windows. Count and volume do not require them."""
    names = ("pay","pay_value","pay_people","pay_both","active","chosen_retail","pay_retail","direct",
             "base_paid","base_loss","base_pay_loss","base_initiated","base_received","base_inventory",
             "exchange_media_score",NO_FRICTION)
    counts = {k:matrix(daily[k]) for k in names}
    rows = []
    for metric in (KEY,"living_standard_mean","production_total"):
        for width in (5,10,20):
            for offset in range(width):
                grid,(a,b,c) = grid_pairs(macro,metric,width,offset,.2)
                groups = {k:window(v,width,offset) for k,v in counts.items()}
                if len(grid["last"])!=len(groups["pay"]):
                    raise ValueError("Phase axis differs from payments")
                row = dict(metric=metric,width=width,offset=offset,n=len(a))
                for k,values in groups.items():
                    score = k in SCORES or k==NO_FRICTION
                    out,_ = compare(values,a,b,score)
                    row[k] = dict(share_up=out["share"]["up"],rare_up=out["rare"]["up"],
                                  both_down=out["both_down"],median=out["share"]["median"],
                                  rare_median=out["rare"]["median"])
                rows.append(row)
    return rows


def journal(data,macro):
    grid = periodize(macro,10,0)
    rows=[]
    for i,last in enumerate(grid["last"]):
        stop = int(last)
        start = stop-9
        point = section(data,start,stop)
        crowd, _ = coverage(data,start,stop)
        row = dict(first=start,last=stop,ls=float(grid[KEY][i]),gini=float(grid["living_standard_gini"][i]),
                   effective=crowd["effective_goods"],top=crowd["top10"][0],top_share=crowd["largest"])
        for band,v in point.items():
            for kind,items in v.items():
                for k,u in items.items():
                    row[f"{band}_{kind}_{k}"] = u
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows or any(row.keys()!=rows[0].keys() for row in rows):
        raise ValueError("Empty or inconsistent table")
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return digest(path)


def run(root):
    q,macro,events,counts,stamps = observations(root)
    data = extra_fields(q)
    phases,pairs,details = contrast(data,events)
    controls = consistency(macro,data)
    windows = journal(data,macro)
    products,periods = [],{}
    for a,b in RANGES:
        stats,items = coverage(data,a,b)
        products.extend(items)
        periods[f"{a}_{b}"] = dict(**stats,data=section(data,a,b))
    if len(controls)!=105 or len(windows)!=290 or len(details)!=48 or len(products)!=500:
        raise ValueError("Incomplete panel")
    tables = {}
    for k,rows in (("events",details),("goods",products),("blocks",windows)):
        file = root/f"price_local_money_{k}.csv"
        tables[file.name] = write_csv(file,rows)
    _atomic_write_json(root/"price_local_money.json",
        dict(inputs=stamps,counts=counts,phases={str(k):v for k,v in phases.items()},pairs=pairs,
             sensitivity=controls,periods=periods,tables=tables))
    print("counts",counts,"distinct phases",len(phases))
    for k in ("pay","pay_both","active","chosen_retail","exchange_media_score",NO_FRICTION):
        v = pairs["peak_bottom"][k]
        print(k, "share up", v["share"]["up"], "rare up", v["rare"]["up"],
              "both down",v["both_down"], "change",v["share"]["median"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(opt.results)
