"""Did assembly and wholesale persist on newly produced goods in two disjoint periods?"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.observe_price_chains import replay
from scripts.price_chain_combined import Channels, compare
from scripts.price_chain_channels import accounts
from scripts.price_chain_events import EVENT, LONG, PAYMENT, RETURN, UNKNOWN
from scripts.price_chain_routes import CUTS, batches, diversity, edge_ids
from scripts.price_collection import farm_routes

CHANNELS = ("farm_hub", "collector_wholesale", "collector_trade_joint")


def classify(rows, n, cut):
    r, w = rows["route"], rows["qty"]
    last = rows["length"].astype(int)-1
    upstream = diversity(r[:, 1], r[:, 0], w, n)
    downstream = diversity(r[:, 1], r[:, 2], w, n)
    num, ratio, mid = cut
    collectors = (upstream+1.e-10 >= num) & (upstream+1.e-10 >= ratio*downstream)
    merge, split = batches(rows, r, last, w, n)
    flags = farm_routes(rows, n, collectors, merge, split, num, mid)
    return {k: flags[k] for k in CHANNELS}, merge


def match(old, new):
    """Membership for packed actor ids. Repeated deliveries are not new partners."""
    return np.isin(new, np.unique(old), kind="sort")


def same_mix(mass, category, target, control):
    """Reweight comparison flows to the focal length and payment composition."""
    all_mass = np.bincount(category, weights=mass, minlength=26)
    same = np.bincount(category, weights=mass*control, minlength=26)
    exposed = np.bincount(category, weights=mass*target, minlength=26)
    return float((exposed * (same/np.where(all_mass > 0., all_mass, 1.))).sum())


def recurrence(old, new, n, field, before, now, pooled):
    """Measure renewal of a first intermediary, the next relationship and the upstream triad."""
    depth = 4 if field == "farm_hub" else 5
    past = old[old["length"] >= depth]
    good_old = old[before]
    take = new["length"] >= depth
    if np.any(now & ~take) or np.any(before & (old["length"] < depth)):
        raise ValueError("Invalid pathway depth")
    all_now = new[take]
    target = now[take]
    r = all_now["route"]
    w = all_now["qty"]
    group = (2*all_now["length"]+((all_now["flags"] & PAYMENT) != 0)).astype(int)
    here = r[:, 1].astype(np.int64)
    hub = r[:, 2]
    segment = edge_ids(r, 1, n)
    triad = segment*n+r[:, 0]
    observed_link = match(edge_ids(past["route"], 1, n), segment)
    prior = good_old["route"]
    old_segment = edge_ids(prior, 1, n)
    old_triad = old_segment*n+prior[:, 0]
    repeated_person = match(prior[:, 1], here)
    both_roles = repeated_person & match(prior[:, 2], hub)
    prior_link = match(old_segment, segment)
    prior_triad = match(old_triad, triad)
    if np.any((prior_triad & ~prior_link) | (prior_link & ~both_roles) |
              (prior_link & ~observed_link)):
        raise ValueError("Non-nested repeat events")
    merged = pooled[take]
    def weighted(selection):
        return float(w[target & selection].sum())
    return dict(early=float(good_old["qty"].sum()), late=float(w[target].sum()),
                eligible=float(w.sum()), matched_first=weighted(repeated_person),
                matched_both=weighted(both_roles), established_link=weighted(observed_link),
                matched_link=weighted(prior_link), matched_triad=weighted(prior_triad),
                matched_link_pooled=weighted(prior_link & merged),
                matched_link_no_pay=weighted(prior_link & ((group % 2) == 0)),
                expected_first=same_mix(w, group, target, repeated_person),
                expected_link=same_mix(w, group, target, prior_link),
                expected_established=same_mix(w, group, target, observed_link),
                expected_triad=same_mix(w, group, target, prior_triad),
                senders=int(np.unique(here[target]).size),
                links=int(np.unique(segment[target]).size),
                regular_senders=int(np.unique(here[target & repeated_person]).size),
                regular_links=int(np.unique(segment[target & prior_link]).size),
                old_links=int(np.unique(old_segment).size),
                # Count a single second shipment once even if split among many consumers.
                shipments=int(np.unique(all_now["second"][target]).size),
                repeated_shipments=int(np.unique(all_now["second"][target & prior_link]).size))


def two_periods(lots, n, begin, middle, end):
    if (middle-begin+1 != end-middle or end <= middle or
            np.any(lots["tick"] < begin) or np.any(lots["tick"] > end) or
            np.any(lots["birth"] > lots["tick"])):
        raise ValueError("Invalid equal duration delivery samples")
    valid = ((lots["flags"] & (UNKNOWN | RETURN | LONG)) == 0) & (lots["length"] >= 2)
    a = valid & (lots["birth"] >= begin) & (lots["tick"] <= middle)
    b = valid & (lots["birth"] > middle)
    early = lots[a & (lots["length"] >= 4)]
    late = lots[b & (lots["length"] >= 4)]
    q = lots["qty"]
    info = dict(early=float(q[a].sum()), late=float(q[b].sum()),
                early_all=float(q[valid & (lots["tick"] <= middle)].sum()),
                late_all=float(q[valid & (lots["tick"] > middle)].sum()))
    for label, cut in CUTS.items():
        before, _ = classify(early, n, cut)
        now, merged = classify(late, n, cut)
        info[label] = {k: recurrence(early, late, n, k, before[k], now[k], merged)
                       for k in CHANNELS}
    return info


def summarize_sales(before, after, via, mix, n):
    selected = after[via]
    src = edge_ids(before["route"], 1, n)
    dst = edge_ids(selected["route"], 1, n)
    ids, index, inverse = np.unique(selected["second"], return_index=True, return_inverse=True)
    links = dst[index]
    if np.any(dst != links[inverse]) or np.any(ids == 0):
        raise ValueError("A single sale has multiple counterparties")
    pooled = mix[via][index]
    if np.any(mix[via] != pooled[inverse]):
        raise ValueError("A single sale has inconsistent mixing")
    gross = selected["second_gross"][index]
    net = gross*selected["second_yield"][index]
    qty = np.bincount(inverse, weights=selected["qty"], minlength=len(ids))
    if (np.any(qty > net*1.00000001 + 1.e-6) or np.any(gross <= 0.) or np.any(net > gross)
            or not np.isfinite([qty, gross, net]).all()):
        raise ValueError("Invalid sale coverage")
    # Retain only the largest individual parcel per sale between books.
    rank = np.lexsort((np.arange(len(selected)), -selected["qty"], inverse))
    pick = rank[np.unique(inverse[rank], return_index=True)[1]]
    return dict(ids=ids, links=links, pooled=pooled, gross=gross, net=net, qty=qty,
                prior=match(src, links), witness=selected[pick])


def witnesses(lots, n, begin, middle):
    keep = ((lots["flags"] & (LONG | RETURN | UNKNOWN)) == 0) & (lots["length"] >= 4)
    a = lots[keep & (lots["birth"] >= begin) & (lots["tick"] <= middle)]
    b = lots[keep & (lots["birth"] > middle)]
    old, _ = classify(a, n, CUTS["strict"])
    new, mix = classify(b, n, CUTS["strict"])
    return {f:summarize_sales(a[old[f]], b, new[f], mix, n) for f in CHANNELS}


def packet(a):
    return dict(route=a["route"][:a["length"]].tolist(), birth=int(a["birth"]), use=int(a["tick"]),
                parcel_net=float(a["qty"]), pay=int(a["pay"]), first=int(a["first"]), last=int(a["latest"]))


def witness_path(lots, n, begin, middle, serial, role):
    early = (lots["birth"] >= begin) & (lots["tick"] <= middle)
    keep = ((lots["flags"] & (UNKNOWN | RETURN | LONG)) == 0) & (lots["length"] >= 4)
    old = lots[keep & early]
    new = lots[keep & (lots["birth"] > middle)]
    flags, _ = classify(new, n, CUTS["strict"])
    eligible = flags[role] & (new["second"] == serial)
    if not eligible.any():
        raise ValueError("Chosen shipment unavailable")
    selected = new[eligible]
    a = selected[np.argmax(selected["qty"])]
    sender, hub = map(int, a["route"][1:3])
    # Compute assembly at the first processing position using all fresh onward volumes.
    # A shipment can also have units that go directly from wholesale to consumption.
    event = new[new["second"] == serial]
    if not np.all((event["route"][:,1] == sender) & (event["route"][:,2] == hub)):
        raise ValueError("Nonunique delivery")
    supply = new[new["route"][:,1] == sender]
    forwarded = new[(new["length"] >= 5) & (new["route"][:,2] == hub)]
    old_flags, _ = classify(old, n, CUTS["strict"])
    prior = old[old_flags[role] & (old["route"][:,1] == sender) & (old["route"][:,2] == hub)]
    def describe(parts, pos):
        origins, ids = np.unique(parts["route"][:,pos], return_inverse=True)
        amount = np.bincount(ids, weights=parts["qty"]).astype(float)
        return dict(count=len(origins), effective=float(amount.sum()**2 / (amount @ amount)) if len(origins) else 0.)
    return dict(serial=int(serial), link=[sender, hub], gross=float(a["second_gross"]),
                net=float(a["second_yield"]*a["second_gross"]), used=float(selected["qty"].sum()),
                origins=describe(event, 0), supplies=describe(supply, 0), customers=describe(supply, 2),
                via_sources=describe(forwarded, 1), via_receivers=describe(forwarded, 3),
                earlier_sales=len(np.unique(prior["second"])), **packet(a))


def overlap(x, y):
    serials, i, j = np.intersect1d(x["ids"], y["ids"], assume_unique=True, return_indices=True)
    for k in ("links", "gross", "net"):
        if not np.array_equal(x[k][i], y[k][j]):
            raise ValueError("Books disagree on a physical settlement")
    both = x["prior"][i] & y["prior"][j]
    pooled = x["pooled"][i] & y["pooled"][j]
    repeated = both & pooled
    counts = dict(sales=len(serials), union=len(x["ids"])+len(y["ids"])-len(serials),
                  repeated=int(both.sum()), pooled=int(pooled.sum()), pooled_repeat=int(repeated.sum()),
                  links=len(np.unique(x["links"][i])), regular=len(np.unique(x["links"][i][both])))
    if not len(serials):
        return counts, None
    # Prefer agreement on both repeated role and pooling, then pooling, then recurrence.
    # Rank by the smaller of the two assigned quantities; not a physical lower bound.
    score = np.minimum(x["qty"][i], y["qty"][j])
    mask = next(m for m in (repeated, pooled, both, np.ones(len(i), bool)) if m.any())
    best = int(np.argmax(np.where(mask, score, -1.)))
    counts.update(pooled_example=bool(pooled[best]), repeat_example=bool(both[best]),
                  fifo_used=float(x["qty"][i[best]]), lifo_used=float(y["qty"][j[best]]),
                  fifo_path=packet(x["witness"][i[best]]))
    return counts, int(serials[best])


def breadth(ids, mass, n):
    if not len(ids):
        return dict(people=0, effective=None, top=None)
    w = np.bincount(ids, weights=mass, minlength=n)
    return dict(people=int((w > 0.).sum()), effective=float(w.sum()**2 / (w @ w)),
                top=float(w.max() / w.sum()))


def passage(rows, n):
    """Count handlers for the same delivered parcels at each step, by exact path length."""
    known = ((rows["flags"] & (UNKNOWN | RETURN | LONG)) == 0) & (rows["length"] >= 2)
    result = {}
    for key, use in (("all", known), ("no_immediate", known & ((rows["flags"] & PAYMENT) == 0))):
        item = {}
        for transfers in range(1, 6):
            keep = use & (rows["length"] == transfers+1)
            r = rows["route"][keep, :transfers+1]
            w = rows["qty"][keep]
            steps = [breadth(who, w, n) for who in r.T]
            item[str(transfers)] = dict(qty=float(w.sum()), steps=steps)
        result[key] = dict(total=float(rows["qty"][use].sum()), deliveries=item)
    return result


def indirect_reach(rows, n, contacts, meetings, expected):
    """Count meaningful deliveries beyond the observed direct neighborhood, per good."""
    valid = (rows["flags"] & (UNKNOWN | LONG | RETURN) == 0) & (rows["length"] >= 2)
    r = rows["route"][valid]
    q = rows["qty"][valid]
    length = rows["length"][valid].astype(int)
    i = r[:, 0].astype(np.int64)
    j = r[np.arange(len(i)), length-1].astype(np.int64)
    ids, by_pair = np.unique(i*n+j, return_inverse=True)
    producers, buyers = np.divmod(ids, n)
    w = np.bincount(by_pair, weights=q, minlength=len(ids)).astype(float)
    outside = np.bincount(buyers, weights=w, minlength=n)
    weight = np.bincount(producers, weights=w, minlength=n)
    top = int(weight.argmax())
    far = ~(contacts[producers, buyers] | contacts[buyers, producers] |
            meetings[producers, buyers] | meetings[buyers, producers])
    if top != expected["id"] or not np.isclose(weight[top], expected["share"], rtol=1.e-10):
        raise ValueError("Inconsistent source rank")
    substantial = w >= .10*outside[buyers]
    major = w >= .5*outside[buyers]
    def reach(flag):
        links = np.bincount(producers[flag], minlength=n)
        return dict(top=int(links[top]), maximum=int(links.max()),
                    above100=int((links > 100).sum()),
                    recipients=len(np.unique(buyers[flag])),
                    amount=float(w[flag].sum()))
    result = dict(remote=reach(far), material=reach(substantial),
                  distant_material=reach(far & substantial), major=reach(major),
                  distant_major=reach(far & major))
    if (expected["substantial"] != result["material"]["top"] or
            expected["max_substantial"] != result["material"]["maximum"]):
        raise ValueError("Substantial reach did not reconstruct")
    return result


def partition(archive, files):
    """Project the independent stock constraint for each product without reordering it."""
    archive.seek(0)
    magic, n, m, first, cutoff, end = struct.unpack("<4s5I", archive.read(24))
    if magic != b"DCH2" or not 1 <= len(files) <= m:
        raise ValueError("Invalid physical stream")
    borders = np.linspace(0, m, len(files)+1, dtype=int)
    parts = list(zip(files, borders[:-1], borders[1:], strict=True))
    for f, lo, hi in parts:
        f.write(struct.pack("<4s5I", magic, n, hi-lo, first, cutoff, end))
    for cycle in range(first, end+1):
        tick, count = struct.unpack("<II", archive.read(8))
        if tick != cycle:
            raise ValueError("Wrong partition period")
        rows = np.frombuffer(archive.read(EVENT.itemsize*count), dtype=EVENT, count=count)
        if np.any(rows["good"] >= m):
            raise ValueError("Unknown product in physical stream")
        stock = np.frombuffer(archive.read(8*n*m), dtype="<f8", count=n*m).reshape(n,m)
        for f, lo, hi in parts:
            part = rows[(rows["good"] >= lo) & (rows["good"] < hi)]
            part["good"] -= np.uint32(lo)
            f.write(struct.pack("<II", tick, len(part)))
            f.write(part.tobytes())
            f.write(stock[:,lo:hi].tobytes())
    if archive.read(1):
        raise ValueError("Trailing bytes in physical ledger")


def bounded_accounts(exe, archive, tmp, splits):
    archive.flush()
    with ExitStack() as stack:
        if splits > 1:
            pieces = [stack.enter_context(tempfile.TemporaryFile(dir=tmp)) for _ in range(splits)]
            partition(archive, pieces)
        else:
            pieces = [archive]
        panels = []
        for f in pieces:
            f.seek(0)
            panels.append(json.loads(subprocess.check_output([exe.resolve()], stdin=f)))
    return dict(threshold=np.concatenate([p["threshold"] for p in panels], axis=1).tolist(),
                source=[v for p in panels for v in p["source"]],
                consumed=[v for p in panels for v in p["consumed"]],
                max_error=max(p["max_error"] for p in panels))


BOUND_FIELDS = ("total", "two_sellers", "three_sellers", "other_10", "other_25",
                "two_producers", "three_producers", "other_10_direct", "other_25_direct")


def read_assembly(exe, archive, goods, trades):
    archive.flush()
    archive.seek(0)
    data = subprocess.check_output([exe.resolve()], stdin=archive)
    trailer = np.dtype([("events", "<u8"), ("net", "<f8")])
    size = 2*goods*3*len(BOUND_FIELDS)*trailer.itemsize
    if len(data) != 2*trades+size:
        raise ValueError("Missing or repeated directional transfers")
    mask = np.frombuffer(data, dtype="u1", count=2*trades)
    summary = np.frombuffer(data, offset=len(mask), dtype=trailer).reshape(2,goods,3,-1)
    if not np.isfinite(summary["net"]).all() or np.any(summary["net"] < 0):
        raise ValueError("Invalid physical diversity totals")
    if summary["events"][...,0].sum() > len(mask):
        raise ValueError("More shipments than transfer events")
    for j in range(8):
        if np.count_nonzero(mask & (1<<j)) != summary["events"][...,j+1].sum():
            raise ValueError("Disagreement on bound flags")
    def record(a):
        return {key:dict(events=int(row["events"]), net=float(row["net"]))
                for key,row in zip(BOUND_FIELDS, a, strict=True)}
    return mask, [{part:{kind:record(summary[i,g,j]) for j,kind in
                         enumerate(("storage","immediate","payment"))}
                   for i,part in enumerate(("early","late"))} for g in range(goods)]


class Persistence(Channels):
    def finish(self, exe, report):
        if self.first_book or set(self.splits) != {"fifo", "lifo"}:
            raise ValueError("Missing or incomplete paired book")
        n, m, _ = report["dimensions"]
        assembly = exe.with_name("price_assembly.exe")
        masks, summary = read_assembly(assembly, self.archive, m, report["settled"])
        for g, row in enumerate(self.splits["fifo"]):
            for role, counts in row["consensus"].items():
                serials = self.shared[g, role].astype(np.int64)
                if np.any((serials < 1) | (serials > len(masks))) or len(serials) != counts["sales"]:
                    raise ValueError("Wrong shipment identifier")
                mask = masks[serials-1]
                for i,key in enumerate(BOUND_FIELDS[1:]):
                    counts[key] = int(np.count_nonzero(mask & (1<<i)))
                if counts["sales"]:
                    chosen = counts["lifo_path"]["serial"]
                    counts["required"] = [key for i,key in enumerate(BOUND_FIELDS[1:])
                                          if masks[chosen-1] & (1<<i)]
            row["assembly"] = summary[g]
            self.splits["lifo"][g]["assembly"] = summary[g]
        result = self._material(exe, report, n, m)
        result["scripts"]["price_assembly_bounds.rs"] = digest(Path(__file__).with_name("price_assembly_bounds.rs"))
        result["assembly_exe"] = digest(assembly)
        return result

    def _material(self, exe, report, n, m):
        if n*(report["end"]-report["first"]+1) <= 200_000:
            return super().finish(exe, report)
        # Replaying each product independently changes no physical constraint. Avoid
        # growing one contiguous reverse-history allocation into tens of gigabytes.
        splits = min(m, 6)
        raw = bounded_accounts(exe, self.archive, exe.parent, splits)
        files = ("price_chain_combined.py", "price_collection.py", "price_chain_bounds.rs",
                 "price_chain_channels.py", "price_chain_routes.py", "price_chain_people.py",
                 "price_network_stats.py")
        return dict(**self.splits, bounds=accounts(raw, self.volume, self.totals),
                    source=report["source"], dimensions=report["dimensions"], start=report["first"]-1,
                    begin=report["sample"], end=report["end"], trades=report["settled"],
                    checkpoint=report["checkpoint"], native=report["binary"], bounds_partitions=splits,
                    binaries=[report["ledger"], digest(exe)],
                    scripts={name:digest(Path(__file__).with_name(name)) for name in files})

    def stratify(self, panels, network, cutoff):
        super().stratify(panels, network, cutoff)
        length = len(panels["living"])
        self.begin = cutoff-length//2+1
        self.end = cutoff+length//2
        self.first_book = {}
        self.shared = {}

    def consume(self, label, rows, totals, contacts, meetings, reference):
        super().consume(label, rows, totals, contacts, meetings, reference)
        order = np.argsort(rows["good"], kind="stable")
        offsets = np.searchsorted(rows["good"], np.arange(len(reference)+1), sorter=order)
        n = len(contacts)
        for g, base in enumerate(self.splits[label]):
            lots = rows[order[offsets[g]:offsets[g+1]]]
            rec = two_periods(lots, n, self.begin, self.cutoff, self.end)
            np.testing.assert_allclose(rec["early_all"]+rec["late_all"], base["observed"],
                                       rtol=1.e-9, atol=1.e-6)
            np.testing.assert_allclose(rec["late"], base["who"]["origin"]["total"],
                                       rtol=1.e-9, atol=1.e-6)
            base["repeat"] = rec
            base["breadth"] = passage(lots, n)
            base["reach_detail"] = indirect_reach(lots, n, contacts, meetings, base["reach"])
            current = witnesses(lots, n, self.begin, self.cutoff)
            for role, record in current.items():
                if rec["strict"][role]["shipments"] != len(record["ids"]):
                    raise ValueError("Reconstructed wrong shipment count")
            if label == "fifo":
                self.first_book[g] = current
                continue
            if label != "lifo" or g not in self.first_book:
                raise ValueError("Incorrect accounting order")
            control = self.first_book.pop(g)
            agreement = {}
            for role in CHANNELS:
                counts, selected = overlap(control[role], current[role])
                self.shared[g, role] = np.intersect1d(control[role]["ids"], current[role]["ids"],
                                                      assume_unique=True)
                if selected is not None:
                    ex = witness_path(lots, n, self.begin, self.cutoff, selected, role)
                    if counts["fifo_path"]["route"][1:3]!=ex["link"] or not np.isclose(
                            ex["used"], counts["lifo_used"], rtol=1.e-9, atol=1.e-7):
                        raise ValueError("Inconsistent witness")
                    counts["lifo_path"] = ex
                agreement[role] = counts
            base["consensus"] = agreement
            self.splits["fifo"][g]["consensus"] = agreement


def run(folder, start, warm, size, tmp, chains, channels, verify):
    name = f"{folder.name}_{start}_{warm}_{size}.json"
    main, secondary = chains/name, channels/name
    if main.exists() and secondary.exists():
        a = json.loads(main.read_bytes())
        b = json.loads(secondary.read_bytes())
        if b["reference"] != digest(main):
            raise ValueError("Incompatible records")
    else:
        with tempfile.TemporaryFile(dir=tmp) as file:
            audit = Persistence(file)
            a = replay(tmp/"price_chain.exe", folder, start, warm, size, tmp, observer=audit)
            b = audit.finish(tmp/"price_bound.exe", a)
        b["scripts"][Path(__file__).name] = digest(Path(__file__))
    if (a["source"] != folder.as_posix() or a["first"] != start+1 or
            a["matched_cycles"] != warm+size or a["sample"] != start+warm+1 or
            a["end"] != start+warm+size or
            a["checkpoint"] != digest(folder/f"state_{start}"/"checkpoint_latest.npz") or
            a["binary"] != digest(native_binary_path()) or
            b["assembly_exe"] != digest(tmp/"price_assembly.exe") or
            b["binaries"] != [digest(tmp/"price_chain.exe"), digest(tmp/"price_bound.exe")] or
            b["scripts"].get(Path(__file__).name) != digest(Path(__file__)) or
            any(digest(Path(__file__).with_name(k)) != v for k, v in
                {**a["scripts"], **b["scripts"]}.items())):
        raise ValueError("Stale or incompatible recurrence records")
    if verify:
        first, second = [d/name for d in verify]
        compare(json.loads(first.read_bytes()), a)
        previous = json.loads(second.read_bytes())
        if previous["reference"] != digest(first):
            raise ValueError("Missing or incompatible control")
        compare(previous, b, secondary=True)
    if not main.exists():
        if secondary.exists():
            raise ValueError("Missing original reference")
        _atomic_write_json(main, a)
    elif a != json.loads(main.read_bytes()):
        raise ValueError("Refusing to overwrite original history")
    if not secondary.exists():
        b["reference"] = digest(main)
        _atomic_write_json(secondary, b)
    print(name, a["settled"], a.get("end_state", "decisions"), "repeat", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders", nargs="+", type=Path, required=True)
    p.add_argument("--starts", nargs="+", type=int, required=True)
    p.add_argument("--warm", type=int, default=20)
    p.add_argument("--size", type=int, default=20)
    p.add_argument("--tmp", type=Path, default=Path("tmp"))
    p.add_argument("--out", type=Path, nargs=2, required=True, metavar=("ROUTES", "CHANNELS"))
    p.add_argument("--check", type=Path, nargs=2, metavar=("OLD_ROUTES", "OLD_CHANNELS"))
    args = p.parse_args()
    for path in args.out:
        path.mkdir(parents=True, exist_ok=True)
    _worker_setup(8)
    with AwakeGuard():
        for d in args.folders:
            for start in args.starts:
                run(d, start, args.warm, args.size, args.tmp, *args.out, args.check)
