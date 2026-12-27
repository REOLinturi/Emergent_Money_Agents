"""Evaluate role retention over two new 25-cycle periods; never alter agents or prices."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority
from scripts.mature_capture import as_trades, check_state
from scripts.measure_price_cycles import verify_checkpoint
from scripts.observe_price_chains import history
from scripts.price_assortment_routes import slices
from scripts.price_lot_sources import Chronological, KEYS
from scripts.price_sale_days import (Discard, JOBS, POLICIES, EXAMPLE, FIRST, MID, END, LENGTH,
                                     goods_by_period, jobs, observe, verify)
from scripts.run_price_trials import decision_hashes

N = 10000
M = 30
SLOTS = 100
BOOKS = (*POLICIES, "joint")
GATES = (1, 3, 5)
FOCUS = "collector_wholesale"
FILES = (Path(__file__).name, "price_chain_repeats.py", "price_chain_routes.py",
         "price_collection.py", "price_lot_sources.py", "price_sale_days.py",
         "price_chain_events.py", "price_assortment_routes.py", "observe_price_chains.py")
TODAY = np.array([1 << i for i in range(LENGTH)], np.uint32)
POPCOUNT = np.array([i.bit_count() for i in range(256)], np.uint8)


def mask_counts(flags):
    x = np.ascontiguousarray(flags, dtype=np.uint32)
    return POPCOUNT[x.view(np.uint8).reshape((-1, 4))].sum(axis=1)


def pack(g, source, target, n=N):
    return (np.asarray(g, np.int64)*n + np.asarray(source, np.int64))*n + target


def present(sorted_keys, wanted):
    if not len(sorted_keys):
        return np.zeros(len(wanted), dtype=bool)
    idx = np.searchsorted(sorted_keys, wanted)
    return sorted_keys[np.minimum(idx, len(sorted_keys)-1)] == wanted


def checked_schedule(keys, day_masks, amount):
    if (len(keys) != len(day_masks) or len(keys) != len(amount)
            or np.any(keys[1:] <= keys[:-1]) or np.any(day_masks >> LENGTH)
            or not np.isfinite(amount).all() or np.any(amount <= 0.)):
        raise ValueError("Nonunique delivery, invalid date or quantity")
    return keys, day_masks, amount


def schedule(leg, g, start, n=N):
    """Combine consumer fragments first, then count distinct qualifying days."""
    who, peer, day, q = leg
    if (not 0 <= g < M or start not in (FIRST, MID+1)
            or not (len(day)==len(q)==len(who)==len(peer))
            or np.any(who >= n) or np.any(peer >= n) or np.any(who == peer)
            or np.any(peer < 0) or np.any(who < 0) or np.any(q <= 0)
            or np.any(day < start) or np.any(day >= start+LENGTH)):
        raise ValueError("Invalid sale leg or reporting period")
    code = pack(g, who, peer, n)*LENGTH + day - start
    daily, index = np.unique(code, return_inverse=True)
    daily_q = np.bincount(index, weights=q)
    keys, first = np.unique(daily // LENGTH, return_index=True)
    countable = np.where(daily_q >= (g+1)**2, TODAY[daily % LENGTH], np.uint32(0))
    return checked_schedule(keys, np.bitwise_or.reduceat(countable, first), np.add.reduceat(daily_q, first))


def align(left, right):
    """Consensus requires the same good, sender, receiver AND dates; never blend volumes."""
    _, ix, iy = np.intersect1d(left[0], right[0], assume_unique=True, return_indices=True)
    return left[0][ix], left[1][ix] & right[1][iy], None


def qualified(row, threshold):
    return row[0][mask_counts(row[1]) >= threshold]


def tagged(records, ends, g):
    return [{job:schedule(packages, g, start) for job, packages in jobs(lots, N, ends).items()}
            for lots, start in zip(goods_by_period(records), (FIRST, MID+1), strict=True)]


def common(a, b):
    return np.intersect1d(a,b,assume_unique=True)


def overlap(a, b, count):
    return common(qualified(a,count), qualified(b,count))


def join_key(people, outgoing, n=N):
    """True if someone has another recipient of the same good in the same role."""
    own = people // n
    lower = np.searchsorted(outgoing//n, own)
    upper = np.searchsorted(outgoing//n, own, side="right")
    return (upper-lower) > present(outgoing,people).astype(int)


def hits(keys, query):
    take = np.searchsorted(keys, query)
    valid = take < len(keys)
    i = take[valid]
    return np.unique(i[keys[i] == query[valid]])


DATES = 2*LENGTH+1
EVERY = np.uint64((1 << DATES)-1)


def listed(pairs, table):
    """Two directed snapshots, not the current opportunity to transact."""
    n = len(table)
    if (table.ndim != 2 or table.dtype.kind != "i" or not 1 <= table.shape[1] < n
            or np.any((table >= n) | (table < -1)) or pairs.ndim != 1
            or np.any((pairs < 0) | (pairs >= n*n)) or np.any(pairs//n == pairs % n)):
        raise ValueError("Invalid acquaintances or directed pairs")
    row = np.arange(n, dtype=np.int64)[:,None]
    slots = np.sort(table, axis=1)
    if np.any((np.diff(slots,axis=1)==0) & (slots[:,1:]>=0)) or np.any(slots==row):
        raise ValueError("Duplicate or self acquaintance")
    real = (n*row + slots)[slots>=0]
    return present(real, pairs), present(real, (pairs % n)*n + pairs//n)


def by_presence(masks, moves, continued):
    out, back = masks
    active = out | back
    sold = np.all(moves["out"]>0,axis=0)
    traded = np.all(moves["met"]>0,axis=0)
    if (not active.shape == sold.shape == continued.shape or np.any(continued & ~sold)
            or np.any(sold & ~traded) or np.any(active > EVERY)):
        raise ValueError("Unmatched trade and contact histories")
    both = out & back
    groups = {"kept_role":continued, "sale_only":sold & ~continued,
              "other_contact":traded & ~sold, "lapsed":~traded, "all":np.ones_like(continued)}
    always = active == EVERY
    summary = {}
    for name, mask in groups.items():
        def count(test):
            return int(np.count_nonzero(mask & test))

        row = dict(total=int(mask.sum()), never=count(active==0),
                   any_direction_all_dates=count(always), mutual_all_dates=count(both==EVERY))
        for label, t in (("t500",0), ("t525",LENGTH), ("t550",2*LENGTH)):
            bit = np.uint64(1<<t)
            buyer, seller = (back & bit)>0, (out & bit)>0
            row[label] = dict(mutual=count(buyer & seller), buyer_only=count(buyer & ~seller),
                              seller_only=count(seller & ~buyer), neither=count(~(buyer|seller)))
            if sum(row[label].values()) != row["total"]:
                raise ValueError("Inconsistent opening or closing acquaintance counts")
        summary[name] = row
    if sum(summary[k]["total"] for k in groups if k!="all") != len(active):
        raise ValueError("Overlapping continuity categories")
    return summary


class Contact:
    """Track only the union of origin cohorts, in both directions of each exchange."""
    def __init__(self, watch):
        if watch.ndim != 1 or np.any(watch[1:] <= watch[:-1]):
            raise ValueError("Duplicate or unordered selection")
        self.keys = watch
        self.pair, self.back_index = np.unique(watch % (N*N), return_inverse=True)
        self.sales = {k:np.zeros((2, len(watch)),np.uint32) for k in ("out","back","met")}
        self.meetings = np.zeros((2,len(self.pair)),np.uint32)
        self.position = 0
        self.presence = np.zeros((2,len(self.pair)),np.uint64)
        self.snapshots = 0

    def snapshot(self, tick, friends):
        if (tick != END+self.position or tick != END+self.snapshots or self.snapshots >= DATES
                or friends.shape != (N,SLOTS)):
            raise ValueError("Missing or repeated acquaintance snapshot")
        bit = np.uint64(1 << self.snapshots)
        for series, found in zip(self.presence, listed(self.pair, friends), strict=True):
            series[found] |= bit
        self.snapshots += 1

    def availability(self, ids):
        if self.snapshots != DATES:
            raise ValueError("Incomplete acquaintance horizon")
        pos = np.searchsorted(self.keys, ids)
        if np.any(pos >= len(self.keys)) or not np.array_equal(self.keys[pos], ids):
            raise ValueError("Unknown acquaintance query")
        return self.presence[:, self.back_index[pos]]

    def add(self, tick, trade):
        if tick!=END+1+self.position or self.position >= 2*LENGTH:
            raise ValueError("Missing or repeated trade date")
        period, day = divmod(self.position,LENGTH)
        self.position += 1
        a, b = trade["actor"].astype(np.int64), trade["peer"].astype(np.int64)
        for who, peer, g in ((a,b,trade["y"]), (b,a,trade["x"])):
            self.meetings[period, hits(self.pair,who*N+peer)] |= TODAY[day]
            for field, seller, buyer in (("out",who,peer),("back",peer,who)):
                self.sales[field][period,hits(self.keys,pack(g,seller,buyer))] |= TODAY[day]

    def finish(self):
        if self.position != 2*LENGTH:
            raise ValueError("Incomplete contact horizon")
        self.sales["met"] = self.meetings[:,self.back_index]
        if np.any((self.sales["out"] | self.sales["back"]) & ~self.sales["met"]):
            raise ValueError("Unwitnessed trade")
        return self.sales

    def lookup(self, ids):
        pos = np.searchsorted(self.keys, ids)
        if np.any(pos >= len(self.keys)) or not np.array_equal(self.keys[pos], ids):
            raise ValueError("Unobserved reference pair")
        return {k:x[:,pos] for k,x in self.sales.items()}


def rates(selected, recent, movements):
    """Each count refers to a distinct directed starting link; never count a split lot twice."""
    short = np.asarray([present(q, selected) for q in recent])
    other = np.asarray([join_key(selected, q) for q in recent])
    actual = movements["out"]>0
    met = movements["met"]>0
    if np.any(short & ~actual) or np.any(actual & ~met):
        raise ValueError("Fresh forwarding without real sale")
    held = short.all(axis=0)
    still = (short | other).all(axis=0)
    delivered = actual.all(axis=0)
    traded = met.all(axis=0)
    result = dict(origin=len(selected), next=int(short[0].sum()), final=int(short[1].sum()),
                  later_only=int((short[1] & ~short[0]).sum()), continued=int(held.sum()),
                  other_buyer=int((still & ~held).sum()), sender_continued=int(still.sum()),
                  same_sale=int(delivered.sum()), ongoing_contact=int(traded.sum()),
                  contact_only=int((traded & ~delivered).sum()),
                  sale_only=int((delivered & ~held).sum()), broken=int((~traded).sum()),
                  absent=int((~met.any(axis=0)).sum()),
                  reverse=int((movements["back"]>0).all(axis=0).sum()))
    if (sum(result[k] for k in ("continued","sale_only","contact_only","broken")) != len(selected)
            or result["sender_continued"] != result["continued"] + result["other_buyer"]):
        raise ValueError("Pair outcomes do not reconcile")
    return result


def prospective(schedules, threshold, witness):
    early, late, third, fourth = schedules
    old = overlap(early, late, threshold)
    new = overlap(third, fourth, threshold)
    recent = [qualified(d, threshold) for d in (third,fourth)]
    moves = witness.lookup(old)
    answer = rates(old, recent, moves)
    if witness.snapshots:
        answer["network"] = by_presence(witness.availability(old), moves, present(new,old))
    matched = present(old,new)
    if int(matched.sum()) != answer["continued"]:
        raise ValueError("Cannot reconcile entrant and exit cohorts")
    answer.update(future=len(new), entrants=int((~matched).sum()))
    for index, row in enumerate(schedules):
        k, _, q = row
        key = str(index+1)
        if q is None:
            continue
        answer["volume"+key] = float(q.sum())
        answer["from_origin"+key] = float(q[present(old,k)].sum())
        answer["from_retained"+key] = float(q[present(common(old,new),k)].sum())
    return answer


def collect(books, role, book, period):
    if book == "joint":
        return align(*(collect(books,role,b,period) for b in POLICIES))
    parts = [by_good[period][role] for by_good in books[book]]
    return checked_schedule(*(np.concatenate(col) for col in zip(*parts, strict=True)))


def lookup_days(t, key, start):
    keys, masks, volume = t
    index = np.searchsorted(keys, key)
    if index >= len(keys) or keys[index] != key:
        return dict(dates=[], volume=0. if volume is not None else None)
    return dict(dates=calendar(masks[index],start), volume=float(volume[index]) if volume is not None else None)


def calendar(bits, start):
    return [start+i for i,v in enumerate(TODAY) if v & bits]


def extend(early, later, witness):
    results = {}
    g, trader, receiver = EXAMPLE
    key = pack(g, trader, receiver)
    example = {"pair":list(EXAMPLE)}
    if witness.snapshots:
        directions = witness.availability(np.array([key]))
        example["list_dates"] = {name:[END+i for i in range(DATES) if int(vec[0]) & (1<<i)]
                                  for name, vec in zip(("seller","buyer"),directions,strict=True)}
    direct = witness.lookup(np.array([key]))
    example["trades"] = {k:[calendar(row[i,0],END+1+i*LENGTH) for i in range(2)]
                          for k,row in direct.items()}
    for job in JOBS:
        results[job] = {}
        for book in BOOKS:
            rows = [collect(seq,job,book,p) for seq in (early,later) for p in (0,1)]
            if job == FOCUS:
                example[book] = [lookup_days(t,key,FIRST+i*LENGTH) for i,t in enumerate(rows)]
            panels = {}
            for threshold in GATES:
                panels[str(threshold)] = prospective(rows,threshold,witness)
            for x,y in ((1,3),(3,5)):
                if any(panels[str(y)][k] > panels[str(x)][k] for k in ("origin","future","continued")):
                    raise ValueError("Invalid nested cohorts")
            results[job][book] = panels
        for threshold in map(str,GATES):
            for field in ("origin","continued","future"):
                if results[job]["joint"][threshold][field] > min(results[job][b][threshold][field] for b in POLICIES):
                    raise ValueError("Consensus includes unobserved subjects")
    return dict(roles=results, example=example)


def support(books):
    keys = [pack(*EXAMPLE)]
    for job in JOBS:
        for book in POLICIES:
            pair = [collect(books,job,book,p) for p in (0,1)]
            keys.append(overlap(*pair,1))
    return np.unique(np.concatenate([np.atleast_1d(x) for x in keys]))


def start(folder, expected):
    engine = load_checkpoint(folder)
    if (engine.cycle != expected or engine.state.stock.shape != (N,M)
            or engine.config.active_acquaintances != SLOTS or engine.config.acquaintances != SLOTS):
        raise ValueError("Changed dimensions, active contacts or start date")
    engine._inventory_choice_stride = 1_000_000
    engine._trace_price_attempts = True
    return engine


def advance(e, tick):
    payload = _metrics_payload(e.step(), e)
    trades = as_trades(e)
    keys = decision_hashes(e, trades)
    del e._price_attempts
    if (e.cycle!=tick or payload["accepted_trade_count"]!=len(trades) or not check_live(e)
            or e._native_basket_execution["rayon_workers"]!=8):
        raise ValueError("Unexpected cycle or algorithm")
    return trades, payload, keys


def observe_history(folder, tmp, staging, dest, control, basis, witness=None):
    """Reuse the 451-500 clock for the ledger only; engine dates are never shifted."""
    replay = witness is None
    opening = FIRST-1 if replay else END
    shift = opening-(FIRST-1)
    original = history(folder,FIRST,END) if replay else None
    e = start(folder/f"state_{opening}",opening)
    if not replay:
        witness.snapshot(opening,e.state.friend_id)
    if e.state.stock.dtype != np.float64 or not np.array_equal(e.state.base_need,
                           np.broadcast_to(np.arange(1,M+1)**2,(N,M))):
        raise ValueError("Mismatched product requirements or stock type")
    signature = hashlib.sha256()
    stream = Chronological(tmp/"price_precise.exe",staging,e.state.stock,FIRST,FIRST,END,archive=Discard())
    totals = []
    attempts = 0
    logs = []
    states = {}
    try:
        for date in range(FIRST,END+1):
            t = date+shift
            pre = {k:getattr(e.state,k).copy() for k in KEYS}
            trades, outcome, keys = advance(e,t)
            if replay and original[t] != (outcome,keys):
                raise ValueError(f"{folder} differs at {t}")
            signature.update(json.dumps([outcome,keys],sort_keys=True,allow_nan=False).encode())
            attempts += outcome["proposed_trade_count"]
            totals.append(len(trades))
            # Only the read-only parcel observer sees the normalized date.
            ledger = SimpleNamespace(cycle=date, config=e.config, state=e.state)
            stream.record(ledger,pre,trades,keep_original=False)
            if not replay:
                witness.add(t,trades)
                witness.snapshot(t,e.state.friend_id)
                logs.append(dict(cycle=t,metrics=outcome,decisions=keys))
            if date in (MID,END):
                if not replay:
                    path = dest/f"state_{t}"
                    save_checkpoint(e,path,compressed=False)
                    count = verify_checkpoint(e,path)
                    states[str(t)] = dict(fields=count, hashes={
                        ext:digest(path/f"checkpoint_latest.{ext}") for ext in ("json","npz")})
                print(folder.name,t,"checked",flush=True)
        checks, flows = stream.close()
    except BaseException:
        stream.abort()
        raise
    ends = np.cumsum(totals, dtype=np.int64)*2
    observed = dict(start=opening,cycles=len(totals),trades=sum(totals),decisions=signature.hexdigest())
    if replay:
        check_state(e,folder/"state_500")
        if (basis["observed"]!=observed or basis["ends"]!=ends.tolist()
                or basis["attempts"]!=attempts or observed!=control["supplier_meta"]):
            raise ValueError("Previous trajectory mismatch")
    else:
        witness.finish()
        if witness.snapshots != DATES:
            raise ValueError("Missing acquaintance horizon")
        second = start(dest/"state_525",525)
        for expected in logs[LENGTH:]:
            _, metrics, keys = advance(second,expected["cycle"])
            if metrics!=expected["metrics"] or keys!=expected["decisions"]:
                raise ValueError("Restart differs from uninterrupted follow-up")
        verify_checkpoint(second,dest/"state_550")
        _atomic_write_json(dest/"observations.json",dict(rows=logs))
    books, volumes = {}, {}
    for book,file,check in zip(POLICIES,stream.paths,checks,strict=True):
        if check["lifo"] != (book=="lifo"):
            raise ValueError("Wrong lot order")
        panel = []
        amounts = []
        for g,rows in slices(file,M):
            if g!=len(panel):
                raise ValueError("Products not uniquely ordered")
            np.testing.assert_allclose(rows["qty"].sum(),flows["received"][:,g].sum(),
                                       rtol=2.e-9,atol=1.e-6)
            if replay:
                item = observe(rows,g,N,ends,control["channels"][book][g])
                if item!=basis["products"][book][g]:
                    raise ValueError(f"{folder.name} {book} g{g} changed eligible sale days")
            tagged_good = tagged(rows,ends,g)
            if replay:
                for job in JOBS:
                    link = item["jobs"][job]["link"]
                    for days in GATES:
                        both = overlap(tagged_good[0][job], tagged_good[1][job], days)
                        if len(both)!=link[f"count_material_{days}"]:
                            raise ValueError(f"{book} g{g} {job}: link eligibility mismatch")
            panel.append(tagged_good)
            amounts.append([float(a["qty"].sum()) for a in goods_by_period(rows)])
        if len(panel)!=M:
            raise ValueError("Incomplete product list")
        volumes[book] = np.asarray(amounts).sum(axis=0).tolist()
        books[book] = panel
    report = dict(metrics=observed,attempts=attempts,fresh_external=volumes,states=states)
    if not replay:
        report.update(journal=digest(dest/"observations.json"),restart=dict(start=525,end=550))
    return books,report


def run(folder, root, tmp, out):
    if (folder.name not in {f"{s}_{r}-hold" for s in (2129,2131) for r in ("stocked","buffer")}
            or priority()!=64):
        raise ValueError("Only archived trials with idle priority")
    control, stamp = verify(folder,root,tmp)
    source = root/"price_sale_days"/f"30_{folder.name}.json"
    ledger = json.loads((root/"price_sale_day_apv.json").read_bytes())
    basis = json.loads(source.read_bytes())
    if (basis["inputs"]!=stamp or ledger["inputs"][source.as_posix()]!=digest(source)
            or stamp["manifest"]["dimensions"]!=[N,M,SLOTS]):
        raise ValueError("Only a checked 30-good history can continue")
    paths = dict(stamp=stamp,table=digest(root/"price_sale_day_apv.json"),prior=digest(source),
                 methods={k:digest(Path(__file__).with_name(k)) for k in FILES})
    dest = out/folder.name
    file = dest/"results.json"
    if dest.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Follow-up files must be separate from the original history")
    dest.mkdir(parents=True, exist_ok=True)
    if file.exists():
        current = json.loads(file.read_bytes())
        if (current["inputs"]!=paths or digest(dest/"observations.json")!=current["later"]["journal"]
                or any(digest(dest/f"state_{k}"/f"checkpoint_latest.{ext}")!=prev
                       for k,entry in current["later"]["states"].items()
                       for ext,prev in entry["hashes"].items())):
            raise ValueError("Previous study changed")
        return current
    with tempfile.TemporaryDirectory(dir=tmp) as staging:
        before, proof = observe_history(folder,tmp,Path(staging),dest,control,basis)
    watched = Contact(support(before))
    with tempfile.TemporaryDirectory(dir=tmp) as staging:
        after, verification = observe_history(folder,tmp,Path(staging),dest,control,basis,watched)
    output = dict(inputs=paths,early=proof,later=verification, tracked=len(watched.keys),
                  **extend(before,after,watched))
    _atomic_write_json(file,output)
    return output


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path, default=Path("runs/price_ten"))
    p.add_argument("--out",type=Path, default=Path("runs/price_relationships"))
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        results = {}
        for seed in (2129,2131):
            for arm in ("buffer","stocked"):
                tag = f"{seed}_{arm}-hold"
                results[tag] = run(opt.source/tag,opt.results,opt.tmp,opt.out)
                print(tag,results[tag]["roles"][FOCUS]["joint"]["3"],flush=True)
        _atomic_write_json(opt.results/"price_relationships.json",dict(cases=results))
