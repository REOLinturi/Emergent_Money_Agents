"""Distinguish the same upstream relationship, change of supplier and change of role."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.price_relationships import (EVERY, N, LENGTH, align, common, present, qualified)
from scripts.price_sourcing_scale import SIZES, SEEDS, BOOKS
from scripts.price_supplier_days import (CHANNELS, POLICIES, files, pair_keys, read_days, sources)

BLOCKS = {"g0": (0,1), "first4": (0,4), "next26": (4,30), "shared": (0,30),
          "extra": (30,100), "all": (0,100)}


def contacts(file):
    with np.load(file, allow_pickle=False) as handle:
        data = {k: handle[k] for k in ("out", "met", "back", "available", "ids")}
    ids = data["ids"]
    if (ids.ndim != 1 or ids.dtype.kind not in "ui" or np.any(ids[1:] <= ids[:-1])
            or np.any(ids >= 100*N*N) or np.any(ids < 0)
            or np.any(ids % N == ids//N % N)):
        raise ValueError("Invalid tracked relationships")
    if any(v.shape != (2,len(ids)) or v.dtype.kind != "u" or
           np.any(v >> (2*LENGTH+1 if k == "available" else LENGTH))
           for k, v in data.items() if k != "ids"):
        raise ValueError("Invalid follow-up dates")
    if np.any((data["out"] | data["back"]) & ~data["met"]):
        raise ValueError("Sale without same-pair trade")
    return data


def channels(work, g):
    data = {}
    for second in (False, True):
        for book, path in zip(POLICIES, files(work, g, second), strict=True):
            data.setdefault(book, []).extend(read_days(path, second))
    data["joint"] = [{k: align(x[k], y[k]) for k in x}
                     for x,y in zip(*(data[b] for b in POLICIES), strict=True)]
    return data


def participants(a, b, days, n=N):
    received, delivered, links = (common(qualified(a[k], days), qualified(b[k], days))
                                  for k in ("received", "delivered", "onward"))
    if np.any(~present(received, links//n)):
        raise ValueError("A recurring input has no matching receiving dates")
    return common(received, delivered), links


def split_people(first, last, before, after, n=N):
    """Count each intermediary once, even when several of their suppliers continued."""
    retained = common(first, last)
    same = common(before, after)
    started = present(np.unique(before//n), first)
    current = present(last, first)
    old = present(np.unique(same//n), first)
    new = present(np.unique(after//n), first)
    if np.any(old & ~(started & new)):
        raise ValueError("A surviving supplier is not in both cohorts")
    return dict(people=len(first), final_people=len(last), retained=len(retained),
                newcomers=len(last)-len(retained), exits=len(first)-len(retained),
                initial_regular=int(started.sum()), initial_mixed=int((~started).sum()),
                same=int((current & old).sum()), different=int((current & started & new & ~old).sum()),
                no_longer_regular=int((current & started & ~new).sum()),
                newly_regular=int((current & ~started & new).sum()),
                never_regular=int((current & ~started & ~new).sum()),
                stopped_regular=int((~current & started).sum()),
                stopped_mixed=int((~current & ~started).sum()))


def interrupted(first, before, later, days, n=N):
    """Where the day criterion fails, conditional on regular earlier sourcing."""
    group = common(first, np.unique(before//n))
    stamps = np.array([[present(qualified(period[side], gate), group)
                        for side in ("received", "delivered")]
                       for gate in (1, days) for period in later])
    if stamps.shape != (4,2,len(group)):
        raise ValueError("Need both follow-up periods")
    weak, strong = stamps[:2], stamps[2:]
    inbound, outbound = strong.all(axis=0)
    active, remaining = strong.all(axis=1)
    left = ~(inbound & outbound)

    def count(test):
        return int(np.count_nonzero(left & test))

    return dict(inbound_missing=count(outbound), outbound_missing=count(inbound),
                both_missing=count(~(inbound | outbound)), early_only=count(active),
                late_only=count(remaining), neither_period=count(~(active | remaining)),
                both_weak=count(weak.all(axis=(0,1))),
                some_weak=count(weak.all(axis=1).any(axis=0)),
                no_days=count(~weak.any(axis=(0,1))))


def outcomes(good, before, after, later, witness, days, n=N):
    """All arrays align with the initial maker -> intermediary links, including lost ones."""
    wanted = pair_keys(good, before, n)
    index = np.searchsorted(witness["ids"], wanted)
    if np.any(index >= len(witness["ids"])) or not np.array_equal(witness["ids"][index], wanted):
        raise ValueError("Unknown preceding supplier relationship")
    kept = present(after, before)
    left = ~kept
    maker = present(np.unique(after % n), before % n)
    middle = present(np.unique(after//n), before//n)
    if np.any(kept & ~(maker & middle)):
        raise ValueError("A persisting edge is missing an endpoint")
    sent = (witness["out"][:, index] != 0).all(axis=0)
    traded = (witness["met"][:, index] != 0).all(axis=0)
    available = witness["available"][:, index]
    anytime = available[0] | available[1]
    always = anytime == EVERY

    def follows(kind, gate):
        return present(common(*(qualified(z[kind], gate) for z in later)), before)

    onward = follows("onward", 1)
    own, direct = follows("own", days), follows("direct", days)
    shorter = own | direct
    if np.any(kept & ~onward) or np.any((onward | shorter) & ~sent) or np.any(sent & ~traded):
        raise ValueError("A classified parcel has no supporting actual trade")

    def count(test):
        return int(np.count_nonzero(left & test))

    return dict(links=len(before), later_links=len(after), kept=int(kept.sum()), lost=count(left),
                new_links=len(after)-int(kept.sum()), both_switched=count(maker & middle),
                only_maker=count(maker & ~middle), only_intermediary=count(middle & ~maker),
                neither=count(~(maker | middle)), same_product=count(sent), moved_less=count(onward),
                different_trade=count(traded & ~sent), trade_gap=count(~traded),
                absent=count(~witness["met"][:, index].any(axis=0)), listed=count(always),
                listed_and_traded=count(always & traded), listed_and_sold=count(always & sent),
                never_listed=count(anytime == 0), reciprocal=count((available == EVERY).all(axis=0)),
                reverse=count((witness["back"][:, index] != 0).all(axis=0)),
                own=count(own), direct=count(direct), both_short=count(own & direct),
                shorter=count(shorter), shorter_any=count(follows("own",1) | follows("direct",1)))


def validate(r, control):
    if (any(v < 0 for v in r.values()) or r["people"] != control["origin"]
            or r["final_people"] != control["future"] or r["retained"] != control["continued"]
            or r["same"] != control["same_supplier"] or r["links"] != control["sources"]
            or r["kept"] != control["sources_left"]):
        raise ValueError("Upstream analysis changed the published reference groups")
    def total(k, *fields):
        if r[k] != sum(r[name] for name in fields):
            raise ValueError(f"{k} does not reconcile: {fields}")

    total("people", "exits", "retained")
    total("people", "initial_regular", "initial_mixed")
    total("retained", "same", "different", "no_longer_regular", "newly_regular", "never_regular")
    total("initial_regular", "same", "different", "no_longer_regular", "stopped_regular")
    total("initial_mixed", "newly_regular", "never_regular", "stopped_mixed")
    total("exits", "stopped_regular", "stopped_mixed")
    total("stopped_regular", "inbound_missing", "outbound_missing", "both_missing")
    total("stopped_regular", "early_only", "late_only", "neither_period")
    if (r["some_weak"] < r["early_only"] + r["late_only"] or
            not r["both_weak"] <= r["some_weak"] <= r["stopped_regular"] - r["no_days"]):
        raise ValueError("Impossible distribution of delivery days")
    total("links", "kept", "lost")
    total("lost", "both_switched", "only_maker", "only_intermediary", "neither")
    total("lost", "same_product", "different_trade", "trade_gap")
    total("later_links", "kept", "new_links")
    if (r["shorter"] != r["own"] + r["direct"] - r["both_short"]
            or not r["shorter"] <= r["shorter_any"] <= r["same_product"]
            or not r["listed_and_sold"] <= r["listed_and_traded"] <= r["listed"] <= r["lost"]
            or r["moved_less"] > r["same_product"] or r["absent"] > r["trade_gap"]):
        raise ValueError("Incompatible upstream or contact histories")
    return r


def record(good, dates, witness, days, ref, n=N):
    if len(dates) != 4 or any(set(x) != set(CHANNELS if i >= 2 else CHANNELS[2:])
                              for i,x in enumerate(dates)):
        raise ValueError("Need four complete upstream periods")
    first,before = participants(*dates[:2], days, n)
    last,after = participants(*dates[2:], days, n)
    return validate({**split_people(first, last, before, after, n),
                     **interrupted(first, before, dates[2:], days, n),
                     **outcomes(good, before, after, dates[2:], witness, days, n)}, ref)


def recount_followup(work, good):
    """The original study has no later supplier count. Cross-check raw calendar masks."""
    from collections import Counter

    calendars = []
    for path in files(work, good, True):
        periods = []
        with np.load(path, allow_pickle=False) as archive:
            for i in (0,1):
                prefix = f"{i}_onward_"
                periods.append(dict(zip(archive[prefix+"ids"].tolist(),
                                        archive[prefix+"mask"].tolist(), strict=True)))
        calendars.append(periods)
    hits = {}
    for book, days in BOOKS:
        if book == "joint":
            continue
        a, b = calendars[POLICIES.index(book)]
        hits[f"{book}_{days}"] = sum(a[key].bit_count() >= days and b[key].bit_count() >= days
                                      for key in a.keys() & b.keys())
    (a,b), (x,y) = calendars
    counts = Counter(min((a[k]&x[k]).bit_count(), (b[k]&y[k]).bit_count())
                     for k in a.keys() & b.keys() & x.keys() & y.keys())
    for book,days in BOOKS:
        if book == "joint":
            hits[f"{book}_{days}"] = sum(v for n,v in counts.items() if n >= days)
    return hits


def analyze(folder, size, seed, inputs, ref):
    source = folder/"complete.json"
    h = json.loads(source.read_bytes())
    if ((h["goods"], h["seed"]) != (size, seed) or h["inputs"] != inputs
            or len(h["files"]) != 4*size+1
            or any(digest(folder/k) != v for k,v in h["files"].items())):
        raise ValueError("Upstream records do not match the economic history")
    witness = contacts(folder/"contacts.npz")
    items = {f"{book}_{days}": [] for book,days in BOOKS}
    followup = []
    for g, product in enumerate(ref["products"]):
        rows = channels(folder, g)
        followup.append(recount_followup(folder, g))
        for book,days in BOOKS:
            control = product["onward"][book][str(days)]
            spec = f"{book}_{days}"
            row = record(g, rows[book], witness, days, control)
            if row["later_links"] != followup[-1][spec]:
                raise ValueError("Different follow-up counts from raw calendar")
            items[spec].append(row)
    if any(len(v) != size for v in items.values()):
        raise ValueError("Partial product coverage")
    bands = {}
    for spec, products in items.items():
        bands[spec] = {}
        for label,(lo, hi) in BLOCKS.items():
            block = products[lo:hi]
            if block:
                bands[spec][label] = {k:sum(row[k] for row in block) for k in products[0]}
    return dict(goods=size, seed=seed, input=digest(source), bands=bands, series=items, followup=followup)


def run(root, runs, tmp):
    if priority() != 64:
        raise ValueError("Require Idle priority")
    signature, rec, _ = sources(root, tmp)
    samples, table = {}, []
    for m in SIZES:
        for seed in SEEDS:
            label = f"{m}_{seed}"
            r = analyze(runs/"price_supplier_days"/label, m, seed, signature, rec["cases"][label])
            samples[label] = r
            for key, items in r["series"].items():
                table.extend(dict(goods=m, seed=seed, definition=key, good=i, **row)
                             for i, row in enumerate(items))
    target = root/"price_supplier_switch.csv"
    with target.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    _atomic_write_json(target.with_suffix(".json"),
                       dict(inputs=signature, code=digest(Path(__file__)), table=digest(target), cases=samples))
    print("Validated", len(table), "product measurements", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("experiment_results"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--tmp", type=Path, default=Path("tmp"))
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.results, args.runs, args.tmp)
