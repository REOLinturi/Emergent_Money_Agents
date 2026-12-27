"""Test prior breadth against the future pivotal use of an opening stock position."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .position_capture import HORIZON, BEGIN, END, FIRST, SEEDS
    from .mature_capture import LAST
    from .analyze_inventory_choices import AGENTS, GOODS, SIZE
else:
    from position_capture import HORIZON, BEGIN, END, FIRST, SEEDS
    from mature_capture import LAST
    from analyze_inventory_choices import AGENTS, GOODS, SIZE

WINDOW = 5


def transfers(t):
    # Both parties hand over goods. Only own purchases for consumption are outcomes.
    left = t["actor"]*GOODS+t["y"]
    right = t["peer"]*GOODS+t["x"]
    return left*AGENTS+t["peer"], right*AGENTS+t["actor"]


def last_before(keys, when, previous, paid):
    """Last trade before a payment, including earlier trades in this very cycle."""
    links, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    past = previous[links]
    previous[links] = when
    group = inverse.ravel()[paid]
    return np.where(first[group] == paid, past[group], when)


def ledger(trace, dates, n):
    with np.load(trace/f"trade_{n}.npz") as f:
        t = f["trades"]
        no_good = f["good_none"]
    l, r = transfers(t)
    a, b = t["actor"], t["peer"]
    pair = np.minimum(a, b)*AGENTS + np.maximum(a, b)
    paid = np.flatnonzero(~t["inventory"])
    sent = np.r_[l, r]
    last_pair = last_before(pair, n, dates["pairs"], paid)
    last_product = last_before(np.column_stack((l, r)).ravel(), n, dates["goods"], 2*paid)
    # Interleave both directions for chronology; keep the quantity arrays column-wise.
    if len(no_good) != len(paid):
        raise ValueError("Unaligned payment data")
    return dict(sent=sent, gross=np.r_[t["y_gross"], t["x_gross"]],
                net=np.r_[t["y_net"], t["x_net"]], pay=l[paid], none=no_good,
                last_pair=last_pair, last_product=last_product, pair=pair,
                stock=t["inventory"], actor=a, peer=b, got=t["x"], gave=t["y"])


def counts(idx, weights=None):
    return np.bincount(idx, weights=weights, minlength=SIZE)


def history(past, initial):
    sent = np.concatenate([d["sent"] for d in past])
    key = sent//AGENTS
    pay = np.concatenate([d["pay"] for d in past])
    gross = counts(key, np.concatenate([d["gross"] for d in past]))
    net = counts(key, np.concatenate([d["net"] for d in past]))
    # Value at current private quotes of what the agent actually paid per
    # unit received into stock, not an external market quote.
    costs, amounts = np.zeros(SIZE), np.zeros(SIZE)
    ask = initial["ask"].ravel()
    for d in past:
        i = np.flatnonzero(d["stock"])
        k = d["actor"][i]*GOODS
        costs += counts(k+d["got"][i], d["gross"][i]*ask[k+d["gave"][i]])
        amounts += counts(k+d["got"][i], d["net"][len(d["actor"])+i])
    retention = np.divide(net, gross, out=np.zeros_like(net), where=gross > 0)
    margin = np.divide(ask*retention*amounts, costs, out=np.zeros_like(costs), where=costs > 0)-1
    margin[(costs <= 0) | (gross <= 0)] = np.nan
    pairs = np.unique(np.concatenate([d["pair"] for d in past]))
    contacts = np.bincount(np.r_[pairs//AGENTS, pairs % AGENTS], minlength=AGENTS)
    return dict(count=counts(key), breadth=counts(np.unique(sent)//AGENTS),
                paid=counts(pay//AGENTS), pay_peers=counts(np.unique(pay)//AGENTS),
                contacts=np.repeat(contacts, GOODS), gross=gross, margin=margin)


def flags(future, start):
    """The first use at a pair must actually be new at the instant of payment."""
    marks = {}
    for lag, d in enumerate(future):
        key = d["pay"]//AGENTS
        fresh = d["last_product"] < start-WINDOW
        stranger = d["last_pair"] < start-WINDOW
        if np.any(stranger & ~fresh):
            raise AssertionError("Inconsistent history")
        none = d["blocked"][lag]
        if np.any(none & ~d["none"]):
            raise AssertionError("Withdrawal worse than exclusion")
        first = lag == 0
        indicators = dict(use=True, product=d["none"], cut=d["cut"][lag],
                          partial=d["partial"][lag], upper=d["upper_short"][lag],
                          dearer=d["dearer"][lag], none=none, tight=d["short"][lag],
                          fresh=fresh, fresh_none=fresh & none,
                          stranger=stranger, stranger_none=stranger & none,
                          stranger_tight=stranger & d["short"][lag],
                          distant=(d["last_pair"] < start-20) & none,
                          unused=(d["last_product"] < start-20) & none)
        if first:
            indicators.update(today=none, today_fresh=fresh & none, today_new=stranger & none)
        else:
            indicators.update(later=none, later_fresh=fresh & none, later_new=stranger & none)
        if lag >= 3:
            indicators = {"week": none, "week_fresh": fresh & none, "week_new": stranger & none}
        else:
            indicators.update(week=none, week_fresh=fresh & none, week_new=stranger & none)
        for label, cond in indicators.items():
            if label not in marks:
                marks[label] = np.zeros(SIZE, bool)
            marks[label][key if cond is True else key[cond]] = True
    return marks


def unique_payments(trace, path):
    """Count each realized payment once, using the balance at this cycle's start."""
    dates = dict(pairs=np.zeros(AGENTS**2, np.int16), goods=np.zeros(SIZE*AGENTS, np.int16))
    totals = {"rare": {}, "common": {}}
    for day in range(BEGIN, LAST+1):
        d = ledger(trace, dates, day)
        if day < FIRST:
            continue
        with np.load(path/f"position_{day}.npz") as z:
            none, short, hours = z["none"][0], z["short"][0], z["hours"]
            fresh = d["last_product"] < day-WINDOW
            stranger = d["last_pair"] < day-WINDOW
            rare = (d["pay"]//AGENTS) % GOODS < 8
            for label, m in (("rare", rare), ("common", ~rare)):
                row = totals[label]
                for k, flag in dict(pay=True, no_good=d["none"], none=none, tight=short,
                                    new_product=fresh, new_product_none=fresh & none,
                                    stranger=stranger, stranger_none=stranger & none,
                                    stranger_tight=stranger & short,
                                    unseen_none=(d["last_pair"] == 0) & none).items():
                    row[k] = row.get(k, 0) + int(np.count_nonzero(m & flag))
                for k, mask in (("time", m & none), ("stranger_time", m & none & stranger)):
                    row[k] = row.get(k, 0.) + float(hours[mask].sum())
    return totals


def build(trace, path):
    dates = dict(pairs=np.zeros(AGENTS**2, np.int16), goods=np.zeros(SIZE*AGENTS, np.int16))
    cache, days = {}, []
    for n in range(BEGIN, END+1):
        d = cache[n] = ledger(trace, dates, n)
        if n < FIRST:
            continue
        with np.load(path/f"position_{n}.npz") as z:
            for k in ("free", "need", "ask", "bid", "role", "short", "partial", "upper_short",
                      "cut", "dearer"):
                d[k] = z[k]
            d["blocked"] = z["none"]
        start = n-HORIZON+1
        if start < FIRST and n < END:
            continue
        for day in range(start, LAST+1 if n == END else start+1):
            init = cache[day]
            history_data = history([cache[i] for i in range(day-WINDOW, day)], init)
            outcome = flags([cache[i] for i in range(day, min(day+HORIZON, END+1))], day)
            free = init["free"].ravel()
            ids = np.flatnonzero(free > 0).astype(np.int32)
            if np.any(outcome["week"] & (free <= 0)):
                raise AssertionError("Absent opening balance")
            sample = dict(key=ids, cycle=np.full(ids.size, day, np.int16),
                          role=init["role"].ravel()[ids].astype(np.int8),
                          value=(free[ids]*init["ask"].ravel()[ids]).astype(np.float32),
                          cover=(free[ids]/init["need"].ravel()[ids]).astype(np.float32),
                          flat=init["ask"].ravel()[ids] == init["bid"].ravel()[ids])
            for k, v in history_data.items():
                sample[k] = v[ids].astype(np.float32 if k in ("margin", "gross") else np.int32)
            sample.update({k: v[ids] for k, v in outcome.items()})
            days.append(sample)
            del cache[day-WINDOW]
    if len(days) != LAST-FIRST+1:
        raise AssertionError("Incomplete panel")
    return {k: np.concatenate([day[k] for day in days]) for k in days[0]}

BASIC = "use product cut partial upper dearer none tight fresh fresh_none stranger stranger_none stranger_tight".split()
EXTENDED = BASIC + "today today_fresh today_new later later_fresh later_new".split()


def describe(d, m, fields):
    return dict(n=int(m.sum()), value=float(d["value"][m].sum(dtype=float)),
                **{k: int(d[k][m].sum()) for k in fields})


def matched(d, idx, factors, high, fields):
    """Match exactly on discrete strata; each side gets the smaller cell mass."""
    code = np.zeros(len(idx), np.int64)
    for x in factors:
        v = x[idx].astype(np.int64)
        v -= v.min(initial=0)
        radix = int(v.max(initial=0))+1
        if code.max(initial=0) > np.iinfo(np.int64).max//radix-1:
            _, code = np.unique(code, return_inverse=True)
        code = code*radix + v
    _, groups = np.unique(code, return_inverse=True)
    wider = high[idx]
    size = [np.bincount(groups, weights=(wider == b).astype(float)) for b in (False, True)]
    mass = np.minimum(*size)
    result = dict(weight=int(mass.sum()), cells=int((mass > 0).sum()))
    for b, label in enumerate(("narrow", "wide")):
        sel = (wider == b) & (mass[groups] > 0)
        g = groups[sel]
        weight = mass[g]/size[b][g]
        take = idx[sel]
        result[label] = dict(n=len(take), agents=len(np.unique(d["key"][take]//GOODS)),
                             **{k: float(weight[d[k][take]].sum()) for k in fields})
    return result


def compare(d):
    good = d["key"] % GOODS
    rare = good < 8
    cycle = d["cycle"]
    count = d["count"]
    breadth = d["breadth"]
    pay = d["paid"]
    if np.any((breadth > count) | ((count == 0) != (breadth == 0))):
        raise AssertionError("Invalid observed acceptance")
    level = lambda v: np.floor(np.log2(np.maximum(1e-8, v))).astype(np.int16)
    phase = (cycle-FIRST)//15
    cover = level(d["cover"])
    own = [good, d["role"], cover, phase]
    basic = own + [count, np.minimum(pay, 3)]
    trade = level(d["gross"])
    price = level(d["value"])
    contacts = d["contacts"]//10
    margin = np.floor(np.clip(np.nan_to_num(d["margin"], nan=-2), -2, 2)*5)
    result = {}
    for label, group in (("rare", rare), ("common", ~rare), ("g0", good == 0)):
        rows = result[label] = {}
        for tag, cond in (("all", True), ("zero", breadth == 0), ("one", breadth == 1),
                          ("two", breadth == 2), ("3to5", (breadth >= 3) & (breadth <= 5)),
                          ("6plus", breadth >= 6), ("multi", breadth >= 2),
                          ("repeat", (breadth == 1) & (count >= 2))):
            rows[tag] = describe(d, group & cond, EXTENDED)
        rows["week"] = describe(d, group & (cycle+HORIZON <= END+1), ["week", "week_fresh", "week_new"])
        rows["long"] = describe(d, group & (cycle >= BEGIN+20), ["unused", "distant"])
        if label == "g0":
            continue
        tests = rows["matched"] = {}

        def test(name, keys, mask=True, high=breadth >= 2, fields=BASIC):
            ids = np.flatnonzero(group & (count >= 2) & mask)
            tests[name] = matched(d, ids, keys, high, fields)

        test("main", basic, fields=EXTENDED)
        test("activity", basic+[trade, contacts, price])
        test("margin", basic+[d["flat"], margin, price], np.isfinite(d["margin"]))
        test("actor", [d["key"], cover, count, np.minimum(pay, 3)])
        test("basket", [d["key"]//GOODS, cycle, d["role"], cover, count, np.minimum(pay, 3)])
        test("basket_wider", [d["key"]//GOODS, cycle, d["role"], level(count),
                               np.minimum(pay, 3), cover], count >= 4, 2*breadth > count)
        test("exactly_two", basic, count == 2)
        test("no_paid", basic, pay == 0)
        test("retailer", basic, d["role"] == 11)
        test("first", basic, cycle <= 414)
        test("last", basic, cycle > 414)
        test("long", basic, cycle >= BEGIN+20, fields=["unused", "distant", "fresh_none", "stranger_none"])
        test("week", basic, cycle+HORIZON <= END+1, fields=["week", "week_fresh", "week_new"])
        test("nonoverlap", basic, (cycle-FIRST) % 3 == 0)
        test("used", basic, d["fresh"])
        test("new_used", basic, d["stranger"])
        test("pay_breadth", own+[pay, level(count)], pay >= 2, d["pay_peers"] >= 2)
        test("all_distinct", basic, high=breadth == count)
        test("three", basic, breadth >= 2, breadth >= 3)
        test("half", basic, count >= 4, 2*breadth > count)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trace", "positions", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        replay = json.loads((args.positions/"replay.json").read_text())
        result = dict(replay=replay, lookback=WINDOW, first=FIRST, last=LAST, horizons=[1, 3, HORIZON], arms={})
        for seed in SEEDS:
            name = f"{seed}_inventory_bid"
            path = args.positions/name
            panel = path/"holdings.npz"
            if str(seed) not in replay["arms"]:
                raise ValueError("Incomplete replay")
            if args.reuse:
                with np.load(panel) as f:
                    data = dict(f)
            else:
                data = build(args.trace/name, path)
                np.savez(panel, **data)
            print(seed, "positions", len(data["key"]), flush=True)
            result["arms"][seed] = compare(data)
            result["arms"][seed]["payments"] = unique_payments(args.trace/name, path)
            print(seed, result["arms"][seed]["payments"], flush=True)
            del data
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
