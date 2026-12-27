"""Offline receipt checks for the directed R/Both GPU run, not a behaviour change.

Replay the very first trading day, when each owner has exactly one outgoing
address. A second probe distinguishes repeated receipts from independent
acceptance without presuming which side of a barter transaction is money.
No trace, graph summary or rank can influence the choice of a partner.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab import day, day_trial, dated_receipts, directed_cuts, resident
from scripts.parallel_lab.phenomena import private_gain, receipts
from scripts.parallel_lab.resident_trial import clear


def receipt_groups(rows, n):
    """One unordered pair of people and its two delivered goods, per day.

    Ordering by sender, not by product, preserves the difference between
    reversing an exchange and initiating it from the other end. A leg
    is one good supplied by a person to the other, regardless of intent.
    """
    if not 2 <= n <= 20000 or len(rows) == 0:
        raise ValueError("Expected a non-empty audit day")
    a, b, x, y = [rows[name].astype(np.int64) for name in ("actor", "peer", "x", "y")]
    if (np.any(a == b) or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= n
            or np.any(x == y) or min(x.min(), y.min()) < 0 or max(x.max(), y.max()) >= 100):
        raise ValueError("Invalid pair or commodity")
    # x is delivered by b to a, y is delivered by a to b.
    lo, hi = np.minimum(a,b), np.maximum(a,b)
    lo_gives = np.where(a < b, y, x)
    hi_gives = np.where(a < b, x, y)
    key = ((lo*n + hi)*100 + lo_gives)*100 + hi_gives
    distinct, first, freq = np.unique(key, return_index=True, return_counts=True)
    flipped = ((lo*n + hi)*100 + hi_gives)*100 + lo_gives
    repeated = freq >= 10
    inverse = np.isin(flipped, distinct)
    legs = np.bincount(x, minlength=100) + np.bincount(y, minlength=100)
    bundles = np.bincount(x[first], minlength=100) + np.bincount(y[first], minlength=100)
    # No interest in direction of *payment*. Delivery of g once per pair,
    # even if it travelled back or was swapped with another good.
    pair = lo*n + hi
    pair_good = np.unique(np.concatenate((pair*100 + x, pair*100 + y)))
    pairs = np.bincount(pair_good % 100, minlength=100)
    reverse = np.bincount(x[inverse], minlength=100) + np.bincount(y[inverse], minlength=100)
    for v in (legs,bundles,pairs):
        if not v.sum():
            raise ValueError("Empty denominator")
    if np.any(legs < bundles) or np.any(bundles < pairs) or legs.sum()!=2*len(rows):
        raise ValueError("Unbalanced legs")
    return dict(trades=len(rows), distinct_bundles=len(first),
                max_count=int(freq.max()), frequent=int(freq[repeated].sum()),
                reverse_present=int(inverse.sum()), legs=legs.tolist(), bundles=bundles.tolist(),
                pairs=pairs.tolist(), reverse_legs=reverse.tolist())


def weighted(series):
    """Pool only AFTER deduplication within each day."""
    fields = ("legs","bundles","pairs","reverse_legs")
    result = {}
    totals = {}
    for key in fields:
        v = np.sum([row[key] for row in series], axis=0)
        totals[key] = v
        den = int(v.sum())
        result[key] = dict(total=den, rare=int(v[:25].sum()), rare_fraction=(
            float(v[:25].sum()/den) if den else None), g0=int(v[0]), g1=int(v[1]))
    for name, ids in (("rare",slice(0,25)), ("other",slice(25,None))):
        legs = int(totals["legs"][ids].sum())
        pairs = int(totals["pairs"][ids].sum())
        rev = int(totals["reverse_legs"][ids].sum())
        result[name] = dict(legs_per_pair_good=(legs/pairs if pairs else None),
                            with_exact_reverse=(rev/legs if legs else None))
    return dict(**result, trades=sum(r["trades"] for r in series),
                frequent=sum(r["frequent"] for r in series),
                reverse_present=sum(r["reverse_present"] for r in series))


def bridges(rows):
    """Eligible = a stored receipt followed by another personal agreement.

    This is only an overlap of fungible flows. It does not allocate lots or
    make either leg of a bilateral agreement a designated means of payment.
    """
    if np.any(np.diff(rows["actor"])<0):
        raise ValueError("Outgoing rows must be sorted by owner")
    u=rows[:-1]
    v=rows[1:]
    eligible=u["inventory"] & (u["actor"]==v["actor"])
    if np.any(eligible & ~v["inventory"]):
        raise ValueError("Consumption must precede the inventory session")
    product=u["x"]
    used=eligible & (product==v["y"])
    same=u["peer"]==v["peer"]
    reverse=u["y"]==v["x"]
    overlap=np.minimum(u["x_net"],v["y_gross"])
    if not np.all(np.isfinite(overlap[used])) or np.any(overlap[used]<=0.):
        raise ValueError("Invalid overlap")
    selections=dict(eligible=eligible, reused=used, same_two=used&same&reverse,
                    same_three=used&same&~reverse, other_two=used&~same&reverse,
                    other_three=used&~same&~reverse)
    result={name:np.bincount(product[selected],minlength=100).tolist()
            for name,selected in selections.items()}
    for key in ("same_three","other_three"):
        selected=selections[key]
        # Distinct centres, including at most one observation per good,
        # centre and day. Count separately even if both patterns occur.
        centres=np.unique(u["actor"][selected].astype(np.int64)*100+product[selected])
        result[key+"_centres"]=np.bincount(centres%100,minlength=100).tolist()
    return result


def pool_bridges(items):
    result={}
    for name,ids in (("rare",slice(0,25)), ("other",slice(25,None)), ("g0",slice(0,1))):
        counts={key:sum(sum(entry[key][ids]) for entry in items) for key in items[0]}
        total=sum(counts[k] for k in ("same_two","same_three","other_two","other_three"))
        if total!=counts["reused"] or total>counts["eligible"]:
            raise ValueError("Unbalanced consecutive receipts")
        result[name]=counts
    return result


def chain(rows, n):
    """Inspect one owner's largest same-inventory-order series.

    These are the agent's own consecutive receipts in posting order.
    Count changes of good and of counterparty separately. Never infer
    physical provenance from two compatible flows in a fungible wallet.
    """
    a,b,x,y = [rows[k].astype(np.int64) for k in ("actor","peer","x","y")]
    keep = rows["inventory"]
    if not np.any(keep):
        return None
    key = ((a[keep]*n+b[keep])*100+x[keep])*100+y[keep]
    _,first,counts = np.unique(key,return_index=True,return_counts=True)
    j = np.flatnonzero(keep)[first[counts.argmax()]]
    own = keep & (a == a[j])
    r = rows[own]
    same = (r["peer"]==b[j]) & (r["x"]==x[j]) & (r["y"]==y[j])
    indexes = np.flatnonzero(same)
    within = slice(indexes[0],indexes[-1]+1)
    gap = r[within][~same[within]]
    deals = r[same]
    middle, times = np.unique(
        (gap["peer"].astype(np.int64)*100+gap["x"])*100+gap["y"], return_counts=True)
    if times.size:
        big = int(middle[times.argmax()])
        main = dict(peer=big//10000, want=big//100%100, give=big%100, count=int(times.max()))
    else:
        main = None
    intervals = np.diff(indexes)
    # Strict alternation: exactly one intervening trade consumes the just
    # received good or replenishes the just paid good.
    gap_one = r[indexes[:-1][intervals==2]+1]
    return dict(actor=int(a[j]), peer=int(b[j]), want=int(x[j]), give=int(y[j]),
        same_peer_spends=int(np.sum((gap_one["y"]==x[j]) & (gap_one["peer"]==b[j]))),
        count=len(deals), distinct_others=len(np.unique(gap["peer"])), intervening=len(gap),
        max_intervening=main, consecutive=int(np.sum(intervals==1)),
        alternating=len(gap_one), spends_received=int(np.sum(gap_one["y"]==x[j])),
        replenishes_given=int(np.sum(gap_one["x"]==y[j])),
        reverses=int(np.sum((gap_one["x"]==y[j])&(gap_one["y"]==x[j]))),
        acquired=float(deals["x_net"].sum()), paid=float(deals["y_gross"].sum()),
        passed_on=float(gap["y_gross"][gap["y"]==x[j]].sum()),
        restocked=float(gap["x_net"][gap["x"]==y[j]].sum()))


def scan(cp, e, dev):
    start=e.state.friend_id.copy()
    prices=directed_cuts.prices(cp,dev)
    initial, skill=e.state.stock.copy(),e.state.efficiency.copy()
    snap,clock=dev.step(e,full=False)
    e.state.purchase_price[:],e.state.sales_price[:]=directed_cuts.prices(cp,dev)
    a,times=day_trial.journal(dev)
    rows=receipts(a,e.config.trade_rounding_buffer)
    closed,account=dated_receipts.verify(e,initial,skill,rows,dev.ordered,times)
    gain=private_gain(rows,prices,e.state,closed)
    if (len(a)!=clock["proposed"]+clock["stale"] or len(rows)!=snap.accepted_trade_count
            or not np.array_equal(start[a[:,0].astype(int),a[:,4].astype(int)],a[:,2])):
        raise ValueError("Missing or non-local proposal")
    checks=dict(day=e.cycle,trades=len(rows),stale=clock["stale"],losses=gain["losses"],
                balance=account["balance"],calendar=account["calendar_sha"])
    return rows, checks


def repeat(cp, kernels, n, seed):
    c=scaled_config(seed,"retail",n,100,100)
    e=resident.fresh(c)
    dev=day.Day(cp,kernels,e,width=512,both=True,fast_schedule=True,device_report=True,trace_limit=180)
    _,stats=dev.step(e,full=False)
    if stats["accepted"] or not np.all(np.sum(e.state.friend_id>=0,axis=1)==1):
        raise ValueError("First day should result in one directed choice per person")
    links=np.max(e.state.friend_id,axis=1)
    order,widths,_=dev.schedule(e)
    group=np.empty(n,np.int32)
    group[order]=np.repeat(np.arange(len(widths)),widths)
    if np.any(group==group[links]):
        raise ValueError("Active peers in same group")
    key = sha256()
    for _,v in resident.state_tables(e,dev):
        key.update((v.get() if hasattr(v,"get") else v).tobytes())
    key.update(order.tobytes())
    key.update(widths.tobytes())
    rows, checks=scan(cp,e,dev)
    if not np.array_equal(order,dev.ordered):
        raise ValueError("Order changed during replay")
    # First day with exactly one acquaintance: there is no hidden
    # replacement from a second address.
    if not np.array_equal(rows["peer"],links[rows["actor"]]):
        raise ValueError("Unexpected counterparty")
    seq=np.argsort(np.concatenate(dev.ticket))
    hits=np.concatenate(dev.journal)[seq]
    checks.update(opening=key.hexdigest(),attempts=len(hits))
    return group, links, hits, checks


def compare_first(left, right):
    group,links,a,x=left
    if (x["opening"]!=right[3]["opening"] or not np.array_equal(group,right[0])
            or not np.array_equal(links,right[1])):
        raise ValueError("Different opening or different service groups")
    b=right[2]
    # The first diverging *owner log*, not the first global timestamp
    # difference (unrelated trades can be interleaved freely).
    def sorted_logs(log):
        row=log[np.argsort(log[:,0],kind="stable")]
        count=np.bincount(row[:,0].astype(int),minlength=len(links))
        return row,np.r_[0,count.cumsum()]
    la,ia=sorted_logs(a)
    lb,ib=sorted_logs(b)
    different=[]
    for owner in range(len(links)):
        if not np.array_equal(la[ia[owner]:ia[owner+1]],lb[ib[owner]:ib[owner+1]]):
            different.append(owner)
    result=dict(changed_owners=len(different))
    if not different:
        return result
    first=min(group[different])
    changed=np.array(different)[group[different]==first]
    shared=np.flatnonzero(group==first)
    frequency=np.bincount(links[shared],minlength=len(links))
    peer=int(links[changed[0]])
    def attempts(log):
        return log[(group[log[:,0].astype(int)]==first)&(log[:,2]==peer)]
    sa,sb=attempts(a),attempts(b)
    limit=min(len(sa),len(sb))
    delta=np.flatnonzero(np.any(sa[:limit]!=sb[:limit],axis=1))
    pos=int(delta[0]) if delta.size else limit
    def passage(log):
        section=log[max(0,pos-2):pos+3]
        return dict(first_actor=int(log[0,0]) if len(log) else None, attempts=len(log),
                    context=section[:,[0,1,3,5,6]].astype(int).tolist())
    if np.any(frequency[links[changed]]<2):
        raise ValueError("First change outside shared service: inspect before transfer")
    return dict(**result,first_group=int(first),changed_here=len(changed),peer=peer,
                owners_in_group=int(frequency[peer]),first_distinct_ticket=pos,
                different_next_actor=bool(pos<limit and sa[pos,0]!=sb[pos,0]),
                first=passage(sa),second=passage(sb))


def episode(cp,folder,length):
    data=json.loads((folder/"manifest.json").read_bytes())
    kernels=day.Kernels(cp,data["pages"],True,True)
    n=data["config"]["population"]
    if not 100<n<=20000:
        raise ValueError("Keep the trace small")
    e,dev=resident.Archive(cp).restore(folder,kernels)
    dev.trace_limit=10000
    dev.trace=cp.empty((dev.width,dev.trace_limit,13),cp.float64)
    dev.tickets=cp.empty((dev.width,dev.trace_limit),cp.int32)
    samples=[]
    for i in range(length):
        rows,check=scan(cp,e,dev)
        check.update(receipts=receipt_groups(rows,n), busiest=chain(rows,n), bridge=bridges(rows))
        samples.append(check)
        print(check["day"],check["trades"],(check["busiest"] or {}).get("count",0),flush=True)
    return dict(from_day=data["cycle"],sha256=data["sha256"],n=n,samples=samples)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--population",type=int,default=20000)
    parser.add_argument("--seed",type=int,default=2161)
    parser.add_argument("--replays",type=int,default=4)
    parser.add_argument("--days",type=int,default=4)
    parser.add_argument("--folders",type=Path,nargs="*",default=[])
    args=parser.parse_args()
    if (args.out.exists() or not 102<args.population<=20000 or args.seed<0
            or not 2<=args.replays<=6 or not 1<=args.days<=6):
        parser.error("Use a new report and limited diagnostic samples")
    _worker_setup(8)
    with AwakeGuard():
        import cupy as cp
        kernels=day.Kernels(cp,8,True,True)
        doc=dict(scope=__doc__,script=digest(Path(__file__)),day=digest(Path(day.__file__)),
                 binary=digest(native_binary_path()),kernel=kernels.sha256,
                 priority=priority(),population=args.population,seed=args.seed,
                 second_days=[],comparisons=[],samples=[])
        for i in range(args.replays):
            clear(cp)
            current=repeat(cp,kernels,args.population,args.seed)
            if i==0:
                reference=current
            else:
                doc["comparisons"].append(compare_first(reference,current))
            doc["second_days"].append(current[3])
            print(i,current[3]["trades"],current[3]["opening"][:12],flush=True)
        for folder in args.folders:
            clear(cp)
            doc["samples"].append(episode(cp,folder,args.days))
            _atomic_write_json(args.out,doc)
        samples=[s for panel in doc["samples"] for s in panel["samples"]]
        if samples:
            doc["pooled"]=weighted([item["receipts"] for item in samples])
            doc["bridges"]=pool_bridges([s["bridge"] for s in samples])
            doc["losses"]=sum(item["losses"] for item in samples)
        doc["complete"]=True
        _atomic_write_json(args.out,doc)


if __name__=="__main__":
    main()
