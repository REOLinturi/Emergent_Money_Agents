"""What still passes through a former intermediary without requiring final consumption?

Read-only V replay of 501-550. A receipt routed immediately to personal consumption
cannot supply the next transaction. Track the peer's payment and both inventory legs.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.consumption_metrics import actual_basket
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import verify_checkpoint
from scripts.price_drawdown import transfers, physical_use, balance
from scripts.price_relationships import N, M, LENGTH, END, advance, common, present
from scripts.price_shelf_future import launch
from scripts.price_sourcing_scale import SIZES, SEEDS, BOOKS, verified
from scripts.price_supplier_days import sources
from scripts.price_supplier_switch import BLOCKS, channels, participants

METHODS = (Path(__file__).name, "price_drawdown.py", "price_material_audit.py",
           "price_supplier_switch.py", "measure_price_cycles.py")
FLOW = ("received", "delivered", "direct", "initiated", "payment")


def cohorts(work, case, n=N):
    """Require regular earlier sourcing. Split by the previous study, not raw future trades."""
    size = case["goods"]
    groups = {f"{book}_{days}": [] for book,days in BOOKS}
    for good in range(size):
        entries = channels(work, good)
        for book, days in BOOKS:
            early, links = participants(*entries[book][:2], days, n)
            group = common(early, np.unique(links//n))
            later, _ = participants(*entries[book][2:], days, n)
            alive = present(later, group)
            label = f"{book}_{days}"
            row = case["series"][label][good]
            if (np.any(group >= n) or len(group) != row["initial_regular"]
                    or np.count_nonzero(~alive) != row["stopped_regular"]):
                raise ValueError("Upstream cohort changed")
            groups[label].append((group*size+good, alive))
    ids = np.unique(np.concatenate([g for v in groups.values() for g,_ in v]))
    if not len(ids) or ids[0] < 0 or ids[-1] >= n*size:
        raise ValueError("Invalid origin population")
    return ids, groups


def matches(t, lookup):
    """Yield (position, peer, net amount) in each direction, before aggregating by day."""
    if lookup.ndim != 2 or t["inventory"].dtype != bool:
        raise ValueError("Expected a complete person-by-good index and inventory flag")
    a,b,x,y = (t[k].astype(np.int64) for k in ("actor", "peer", "x", "y"))
    n,m = lookup.shape
    if (np.any(a==b) or np.any(x==y) or any(np.any(k<0) or np.any(k>=limit)
            for k,limit in ((a,n),(b,n),(x,m),(y,m)))):
        raise ValueError("Wrong trade identities")

    def selection(person, item, peer, qty, mask=None):
        idx = lookup[person,item]
        take = idx >= 0
        if mask is not None:
            take &= mask
        return idx[take], peer[take], qty[take].astype(np.float64)

    yield "initiated", selection(a,x,b,t["x_net"],t["inventory"])
    yield "payment", selection(b,y,a,t["y_net"])
    yield "delivered", selection(b,x,a,t["x_net"])
    yield "delivered", selection(a,y,b,t["y_net"])
    yield "direct", selection(a,x,b,t["x_net"],~t["inventory"])


def customers(received, delivered, counts, n):
    """Cancel every possible two-way quantity; then grant the largest net partner for free."""
    def flatten(rows):
        if not rows:
            return np.empty(0,np.int64), np.empty(0,np.float64)
        keys, qty = zip(*rows)
        code, amount = np.concatenate(keys), np.concatenate(qty)
        if (len(code)!=len(amount) or np.any(code<0) or np.any(code>=counts*n)
                or not np.isfinite(amount).all() or np.any(amount<=0)):
            raise ValueError("Invalid bilateral calendar")
        return code, amount
    a,b = flatten(received), flatten(delivered)
    ids, order = np.unique(np.concatenate((a[0], b[0])), return_inverse=True)
    order = order.reshape(-1)
    group = ids // n
    top = {}
    parts = np.split(order, [len(a[0])])
    totals = [np.bincount(ix, weights=qty, minlength=len(ids)).astype(float)
              for ix,(_,qty) in zip(parts,(a,b),strict=True)]
    def add(x):
        return np.bincount(group, weights=x, minlength=counts).astype(float)
    for name,value in (("source",totals[0]-totals[1]), ("receiver",totals[1]-totals[0])):
        top[name] = np.zeros(counts)
        np.maximum.at(top[name], group, value)
    paired = add(np.minimum(*totals))
    return paired, top, add(totals[0]), add(totals[1])


class Period:
    def __init__(self, opening, ids):
        self.n, self.m = opening.shape
        self.ids = ids
        self.count = len(ids)
        if (not self.count or np.any(ids[1:]<=ids[:-1]) or ids[0]<0 or ids[-1]>=self.n*self.m
                or not np.isfinite(opening).all() or np.any(opening<0)):
            raise ValueError("Invalid monitored stock or person-product identifiers")
        self.base = ((ids%self.m + 1)**2).astype(float)
        self.index = np.full(opening.shape,-1,np.int32)
        self.index.flat[ids] = np.arange(self.count)
        self.start = opening.flat[ids].astype(float)
        self.sums = {k:np.zeros(self.count) for k in FLOW}
        self.any = {k:np.zeros(self.count,np.int32) for k in FLOW}
        self.days = {k:np.zeros(self.count,np.int32) for k in FLOW}
        self.produced = np.zeros(self.count)
        self.prefix = np.zeros(self.count)
        self.error = np.zeros(self.count)
        self.incoming, self.outgoing = [], []
        self.length = 0

    def add(self, trades, produced, residual):
        if self.length >= LENGTH or any(a.shape!=self.index.shape or np.any(a<0)
                                       or not np.isfinite(a).all() for a in (produced,residual)):
            raise ValueError("Invalid daily material account")
        self.length += 1
        today = {k:np.zeros(self.count) for k in FLOW}
        for name,(idx,partner,units) in matches(trades,self.index):
            if np.any(units <= 0.) or not np.isfinite(units).all():
                raise ValueError("Invalid transaction size")
            today[name] += np.bincount(idx,weights=units,minlength=self.count)
            if name != "direct" and len(idx):
                store = self.outgoing if name == "delivered" else self.incoming
                store.append((idx.astype(np.int64)*self.n+partner,units))
        today["received"] = today["initiated"] + today["payment"]
        for k,r in today.items():
            self.any[k] += r>0
            self.days[k] += r>=self.base
            self.sums[k] += r
        self.produced += produced.flat[self.ids]
        self.error += residual.flat[self.ids]
        # Credit all production, including for self-use, even before today's first trade.
        self.prefix = np.maximum(self.prefix,self.sums["delivered"] - self.start - self.produced)
        return today

    def finish(self, expected=LENGTH):
        if self.length != expected:
            raise ValueError("Incomplete continuation period")
        canceled, large, incoming, outgoing = customers(self.incoming,self.outgoing,self.count,self.n)
        for measured, reference in ((incoming,"received"),(outgoing,"delivered")):
            np.testing.assert_allclose(measured,self.sums[reference],rtol=1.e-10,atol=1.e-7)
        slack = self.error + 1.e-6 + 1.e-9*(incoming+outgoing+self.start+self.produced)
        free = self.start+self.produced+slack
        lower = outgoing-free
        prefix = np.maximum(self.prefix-slack,0.)
        different = lower-canceled
        if (np.any(prefix>incoming+1.e-6) or np.any(canceled>np.minimum(incoming,outgoing)+1.e-6)
                or np.any(lower>prefix+1.e-6)):
            raise ValueError("Outgoing goods cannot be explained even with all receipts")
        return dict(small=self.any, regular=self.days, received=incoming, delivered=outgoing,
                    total=np.maximum(lower,0.), prefix=prefix, other=np.maximum(different,0.),
                    several_sources=np.maximum(different-large["source"],0.),
                    several_buyers=np.maximum(different-large["receiver"],0.))


def pair(periods):
    if len(periods)!=2:
        raise ValueError("Both calendar periods are required")
    counts = {k:{name:np.stack([p[k][name] for p in periods]) for name in FLOW}
              for k in ("small","regular")}
    data = {k:np.stack([p[k] for p in periods]) for k in periods[0] if k not in counts}
    for k in FLOW:
        x, y = counts["regular"][k], counts["small"][k]
        if np.any((x<0) | (x>y) | (y>LENGTH)):
            raise ValueError("Invalid daily traffic count")
    return dict(**counts, **data)


BOUNDS = ("total","prefix","other","several_sources","several_buyers")


def outcomes(data, index, good, days):
    """Report each test on the very same two periods, once per person-product."""
    z = dict(count=int(len(index)))
    for key in ("small","regular"):
        flags = {name:(data[key][name][:,index] >= days).all(axis=0) for name in FLOW}
        received, delivered = flags["received"], flags["delivered"]
        z.update({key+"_"+k:int(v.sum()) for k,v in flags.items()})
        z[key+"_both"] = int((received & delivered).sum())
        z[key+"_neither"] = int((~received & ~delivered).sum())
    totals = data["small"]
    neither = np.ones(len(index), dtype=bool)
    for k in ("received","delivered"):
        absent = (totals[k][:,index]==0).all(axis=0)
        neither &= absent
        z["no_"+k] = int(absent.sum())
    z["absent"] = int(neither.sum())
    base = float((good+1)**2)
    net = data["delivered"][:,index]
    passing = {}
    for key in BOUNDS:
        amount = data[key][:,index]
        for suffix, limit in (("",base), ("_tenth",np.maximum(base,.1*net))):
            yes = (amount >= limit).all(axis=0)
            z[key+suffix] = int(yes.sum())
            passing[key+suffix] = yes
    for suffix in ("","_tenth"):
        several = passing["several_sources"+suffix] & passing["several_buyers"+suffix]
        z["both_sides"+suffix] = int(several.sum())
    active = (data["regular"]["received"][:,index]>=days).all(axis=0) & (
        data["regular"]["delivered"][:,index]>=days).all(axis=0)
    z["active_prefix"] = int((active & passing["prefix"]).sum())
    z["active_other"] = int((active & passing["other"]).sum())
    return z


def check(row):
    if any(type(x)!=int or not 0<=x<=row["count"] for x in row.values()):
        raise ValueError("Invalid denominator")
    for mode in ("small","regular"):
        total = row[mode+"_received"] + row[mode+"_delivered"] - row[mode+"_both"] + row[mode+"_neither"]
        if total!=row["count"]:
            raise ValueError("Unreconciled activity classes")
    if (not row["regular_both"] <= row["small_both"] <= row["count"] - max(row["no_received"],row["no_delivered"])
            or row["absent"]>min(row["no_received"],row["no_delivered"])
            or not row["active_other"]<=row["active_prefix"]<=min(row["regular_both"],row["prefix"])
            or row["active_other"]>row["other"]):
        raise ValueError("Inconsistent daily activity")
    for k in (*BOUNDS, "both_sides"):
        if row[k+"_tenth"]>row[k]:
            raise ValueError("Larger material threshold has more members")
    for suffix in ("","_tenth"):
        x = lambda k: row[k+suffix]
        if not (x("other")<=x("total")<=x("prefix") and
                x("both_sides")<=min(x("several_sources"),x("several_buyers")) and
                max(x("several_sources"),x("several_buyers"))<=x("other")):
            raise ValueError("Invalid nesting of origin bounds")
    return row


def summarize(steps, ids, groups, prior, m):
    data = pair(steps)
    rows = {}
    for key, populations in groups.items():
        days = int(key.split("_")[1])
        measures = []
        for g, (who, continuing) in enumerate(populations):
            ix = np.searchsorted(ids,who)
            if np.any(ix>=len(ids)) or not np.array_equal(ids[ix],who) or np.any(who%m!=g):
                raise ValueError("Invalid cohort mapping")
            cuts = {"continuing":continuing, "interrupted":~continuing}
            cells = {k:check(outcomes(data,ix[keep],g,days)) for k,keep in cuts.items()}
            row = prior["series"][key][g]
            if (cells["interrupted"]["count"]!=row["stopped_regular"]
                    or sum(v["count"] for v in cells.values())!=row["initial_regular"]):
                raise ValueError("Different regular origin population")
            measures.append(cells)
        if len(measures)!=m:
            raise ValueError("Incomplete product coverage")
        rows[key] = measures
    return rows


def replay(folder, expected, base, size, seed, ids):
    dest = Path(expected["folder"])
    log = verified(dest/"observations.json",expected["journal"])["rows"]
    if len(log)!=2*LENGTH:
        raise ValueError("Incomplete control")
    e = launch(folder/"state_500", END, seed, size)
    if (e.state.stock.dtype!=np.float64 or
            not np.array_equal(e.state.base_need,np.broadcast_to((np.arange(size)+1)**2,(N,size)))):
        raise ValueError("Wrong baseline or stock units")
    stages = []
    seq = hashlib.sha256()
    n, attempts, maximum = 0,0,0.
    for i, original in enumerate(log):
        tick = END+1+i
        start = e.state.stock.copy()
        skill = e.state.efficiency.copy()
        if i%LENGTH==0:
            work = Period(start,ids)
        t, p, keys = advance(e,tick)
        if dict(cycle=tick, metrics=p, decisions=keys)!=original:
            raise ValueError(f"Different history at cycle {tick}")
        n += len(t)
        attempts += p["proposed_trade_count"]
        seq.update(json.dumps([p,keys],sort_keys=True,allow_nan=False).encode())
        f,_ = transfers(t,N,size)
        target,_ = actual_basket(e.state,e.backend,e.config)
        use = physical_use(start,skill,target,e.state.base_need,t,e.config.cycle_time_budget)
        f.update(consumption=use,production=e.state.produced_this_period.astype(float),
                 spoilage=e.state.spoilage.astype(float))
        maximum = max(maximum,balance(start,e.state.stock,f))
        residual = np.abs(start+f["production"]+f["incoming"]-f["outgoing"]-f["spoilage"]-e.state.stock-use)
        today = work.add(t,f["production"],residual)
        np.testing.assert_allclose(today["received"]+today["direct"],f["incoming"].flat[ids],
                                   rtol=2.e-10,atol=1.e-7)
        np.testing.assert_allclose(today["delivered"],(f["outgoing"]-f["friction"]).flat[ids],
                                   rtol=2.e-10,atol=1.e-7)
        if (i+1)%LENGTH==0:
            if verify_checkpoint(e,dest/f"state_{tick}")!=71:
                raise ValueError("Incomplete state comparison")
            stages.append(work.finish())
            print(size, seed, tick, "all trades matched", flush=True)
    identity = dict(start=END,cycles=len(log),trades=n,decisions=seq.hexdigest())
    if (identity!=expected["metrics"] or attempts!=expected["attempts"]
            or identity!=base["metrics"] or attempts!=base["attempts"]):
        raise ValueError("The continuation differs from the original history")
    return stages,dict(metrics=identity,attempts=attempts,maximum=maximum,tracked=len(ids))


def prepare(root, runs, tmp, m, seed):
    signature, rec, continuation = sources(root,tmp)
    label = f"{m}_{seed}"
    store = runs/"price_supplier_days"/label
    switch = root/"price_supplier_switch.json"
    d = json.loads(switch.read_bytes())
    ref = d["cases"][label]
    if (d["inputs"]!=signature or d["code"]!=digest(Path(__file__).with_name("price_supplier_switch.py"))
            or d["table"]!=digest(switch.with_suffix(".csv"))):
        raise ValueError("Original supplier analysis changed")
    dates = verified(store/"complete.json", ref["input"])
    if (dates["goods"]!=m or dates["seed"]!=seed or dates["inputs"]!=signature
            or len(dates["files"])!=4*m+1 or any(digest(store/k)!=v for k,v in dates["files"].items())):
        raise ValueError("Assignment dates changed")
    prior = continuation["cases"][str(m)]
    expected = prior["followup"][str(seed)]
    gate = verified(Path(prior["proof"][str(seed)]["source"]),prior["proof"][str(seed)]["original"])
    history = gate["inputs"]["manifest"]
    folder = runs/("price_ten" if m==M else "price_assortment")/f"{seed}_stocked-hold"
    if (history["history"]!=digest(folder/"complete.json") or history["native"]!=signature["binary"]
            or history["source"]!=folder.as_posix()
            or any(digest(folder/"state_500"/f"checkpoint_latest.{ext}")!=v
                   for ext, v in history["end"].items())
            or any(digest(Path(expected["folder"])/f"state_{k}"/f"checkpoint_latest.{ext}")!=v
                   for k,q in expected["states"].items() for ext,v in q["hashes"].items())):
        raise ValueError("Checkpoint or native library changed")
    inputs = dict(**signature, switch=digest(switch), size=m, seed=seed, history=history["history"],
                  methods={k:digest(Path(__file__).with_name(k)) for k in METHODS})
    return inputs, store, folder, expected, rec["cases"][label]["checks"]["500"], ref


def publish(data,root):
    output = root/"price_supplier_activity.csv"
    cells = []
    summary = {}
    for label, study in data.items():
        m, seed = study["inputs"]["size"], study["inputs"]["seed"]
        if label!=f"{m}_{seed}" or len(study["rows"])!=len(BOOKS):
            raise ValueError("Unexpected observations")
        bands = {}
        for book, days in BOOKS:
            spec = f"{book}_{days}"
            series = study["rows"][spec]
            if len(series)!=m:
                raise ValueError("Wrong number of products")
            for g,r in enumerate(series):
                if set(r)!={"continuing","interrupted"}:
                    raise ValueError("Missing disposition")
                cells.extend(dict(size=m,seed=seed,definition=spec,good=g,group=k,**check(x)) for k,x in r.items())
            bands[spec] = {}
            for name,(lo, hi) in BLOCKS.items():
                if lo<m:
                    bands[spec][name] = {
                        k:check({f:sum(x[k][f] for x in series[lo:hi]) for f in r[k]}) for k in r}
        summary[label] = dict(file=digest(root/"price_supplier_activity"/f"{label}.json"),
                              counts=study["counts"],inputs=study["inputs"],bands=bands)
    if set(summary)!={f"{m}_{s}" for m in SIZES for s in SEEDS}:
        raise ValueError("Missing follow-up")
    with output.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=sorted(cells[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(cells)
    _atomic_write_json(output.with_suffix(".json"),dict(cases=summary, table=digest(output)))
    print("Validated",len(cells),"product-cohort observations",flush=True)


def run(root, runs, tmp):
    if priority()!=64:
        raise ValueError("Use Idle priority")
    base = root/"price_supplier_activity"
    base.mkdir(exist_ok=True)
    data = {}
    for m in SIZES:
        for s in SEEDS:
            label = f"{m}_{s}"
            inputs,store,folder,expected,ref,original = prepare(root,runs,tmp,m,s)
            target = base/f"{label}.json"
            if target.exists():
                result = json.loads(target.read_bytes())
                if (result["inputs"]!=inputs or result["counts"]["metrics"]!=expected["metrics"]
                        or result["counts"]["attempts"]!=expected["attempts"]):
                    raise ValueError("Cannot reuse a different supplier cohort")
            else:
                ids, groups = cohorts(store,original)
                records,counts = replay(folder,expected,ref,m,s,ids)
                rows = summarize(records,ids,groups,original,m)
                result = dict(inputs=inputs,counts=counts,rows=rows)
                _atomic_write_json(target,result)
            data[label] = result
    publish(data,root)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(opt.results,opt.runs,opt.tmp)
