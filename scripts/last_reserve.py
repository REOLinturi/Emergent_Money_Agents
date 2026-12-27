"""Shadow ledgers for changing just one payment. Does not advance a simulation."""
from collections import deque
import json

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_positions import AGENTS, GOODS, SIZE
from scripts.equal_capture import TRACE, OUT, SEEDS
from scripts.equal_cost import available, check_first, expand, read, waste
from scripts.mature_capture import FIRST, LAST
from scripts.necessity_forecast import experience, SOURCE, concat
from scripts.reserve_capture import DEST, gate, last


def select(rows):
    # Minimum current ask-valued outlay; break exact ties by quote order.
    order = np.argsort(rows[:, 3]*rows[:, 6], kind="stable")
    ids, pos = np.unique(rows[order, 0].astype(int), return_index=True)
    return ids, rows[order[pos]]


def room(t, m, event, key, consumption_only):
    """Can later debits of the replacement good still clear at recorded size?"""
    ix = np.flatnonzero(~t["inventory"]) if consumption_only else np.arange(len(t))
    j, loc = expand(key, t["actor"][ix]*GOODS+t["y"][ix])
    i = ix[loc]
    use = i > event[j]
    i, j = i[use], j[use]
    free = np.full(len(key), np.inf)
    needed = t["y_gross"][i]*(1+1/3/t["x_net"][i])
    np.minimum.at(free, j, m[i, 1]-np.maximum(gate(m[i, 3]), m[i, 3]+needed))
    return free


def opportunities(day):
    r = day["rows"]
    a, b, x, y = r[:, :4].astype(int).T
    q = available(*r[:, [4, 5, 6, 8, 9]].T)
    no_payment = np.bincount((a*GOODS+x)[q > 0], minlength=SIZE) == 0
    return r[no_payment[a*GOODS+x]]


def warning(day, d, bid):
    """Direct offers in the original basket only. No later quote or trade."""
    i = np.flatnonzero(~d["inv"])
    r = day["pre"]
    a, b, x, y = r[:, :4].astype(int).T
    amounts = available(*r[:, [4, 5, 6, 8, 9]].T)
    offered = amounts > 0
    keys = a*GOODS+x
    lo, hi = np.full(SIZE, GOODS), np.full(SIZE, -1)
    np.minimum.at(lo, keys[offered], y[offered])
    np.maximum.at(hi, keys[offered], y[offered])
    candidates = np.flatnonzero(offered & (lo[keys] == hi[keys]))
    j, p = expand(d["a"][i]*GOODS+d["y"][i], (a*GOODS+y)[candidates])
    j, p = i[j], candidates[p]
    keep = (b[p] != d["peer"][j]) & (x[p] != d["x"][j])
    keep &= ~d["replace"][j] | ((x[p] != d["z"][j]) & (b[p] != d["other"][j]))
    # Exclude original needs and suppliers already traded with earlier
    # that turn. These first indices are queried only with strict '< i'.
    t = day["t"]
    first = np.full(SIZE, len(t))
    np.minimum.at(first, t["actor"]*GOODS+t["x"], np.arange(len(t)))
    keep &= first[keys[p]] >= d["i"][j]
    peer_keys, starts = np.unique(t["actor"]*AGENTS+t["peer"], return_index=True)
    who, row = expand(a[p]*AGENTS+b[p], peer_keys)
    keep[who[starts[row] < d["i"][j[who]]]] = False
    j, p = j[keep], p[keep]
    held = day["meta"][d["i"][j], 1]
    q = available(r[p, 4], r[p, 5], r[p, 6], held, r[p, 9])
    net = q*(bid[a[p], x[p]]-r[p, 5]/r[p, 6]*d["uy"][j])
    best = np.zeros(len(d["i"]))
    np.maximum.at(best, j, net)
    return (best > np.maximum(0., d["premium"])) & ~d["inv"]


def overlap(t, d, consumption):
    """Flag reuse of the alternative seller's supply or receiving capacity."""
    i = np.flatnonzero(d["replace"])
    active = np.flatnonzero(~t["inventory"]) if consumption else np.arange(len(t))
    own = d["a"][i]*AGENTS+d["other"][i]
    routes = t["actor"][active]*AGENTS+t["peer"][active]
    who, row = expand(own, routes)
    j, r = i[who], active[row]
    same_supply = (t["x"][r] == d["x"][j]) & (d["other"][j] != d["peer"][j])
    same_capacity = t["y"][r] == d["z"][j]
    mask = (r > d["i"][j]) & (same_supply | same_capacity)
    return np.bincount(j[mask], minlength=len(d["i"])) > 0


def combined(day, d, bid, capacity):
    """Post-hoc sensitivity: one full offer replaces two adjacent purchases."""
    t = day["t"]
    ix = d["i"]
    nxt = np.minimum(ix+1, len(t)-1)
    m = d["replace"] & ~d["inv"] & ~t["inventory"][nxt] & (nxt != ix)
    m &= (t["actor"][nxt] == d["a"]) & (t["peer"][nxt] == d["other"])
    m &= (t["x"][nxt] == d["x"]) & (t["y"][nxt] == d["z"])
    size = t["x_net"][ix] + t["x_net"][nxt]
    gap = capacity-size
    m &= (abs(gap) <= .001) & (abs(gap) <= size*1.e-6)
    # Keep the original warning strictly ex ante. Adjacency, realized
    # quantities and subsequent capacity are outcome checks, not features.
    gross = d["debit"]*capacity/t["x_net"][ix]
    charge = gross-t["y_gross"][nxt]
    changed = dict(d, i=nxt)
    m &= ~overlap(t, changed, True)
    m &= room(t, day["meta"], nxt, d["a"]*GOODS+d["z"], True) > charge
    m &= charge > 0
    price = charge*d["uz"] - d["qty"]*d["uy"] - gap*bid[d["a"], d["x"]]
    m &= price > 0
    changed.update(premium=price)
    evaluate(day["strict"], changed, d["qty"], charge, m, bid, day["efficiency"], 0)
    d["combined"] = m
    d["combined_win"] = m & (changed["gain0"] > price)
    d["combined_exact"] = m & (gap == 0)
    d["combined_net"] = np.where(m, changed["gain0"]-price, 0.)


def evaluate(rows, d, left, due, ok, bid, eff, h):
    """One new purchase at most. No repeat spending or subsidized replacement."""
    key = d["a"]*GOODS + d["y"]
    a, b, x, y = rows[:, :4].astype(int).T
    j, p = expand(key, a*GOODS+y)
    good = ok[j] & (b[p] != d["peer"][j]) & (b[p] != d["other"][j])
    good &= (x[p] != d["x"][j]) & (x[p] != d["z"][j])
    j, p = j[good], p[good]
    cap, rate, ty, _, held, floor, _ = rows[p, 4:].T
    q = available(cap, rate, ty, held+left[j], floor)
    use = q > 0
    j, p, q = j[use], p[use], q[use]
    cost = q*rate[use]/ty[use]
    # Compare both residual balances at unchanged decision-date valuations.
    # A threshold crossing can also unlock part of the original balance.
    extra = q * bid[a[p], x[p]] - cost*d["uy"][j]
    hours = q/eff[a[p], x[p]] - cost*d["time_y"][j]
    best, time = np.zeros(len(key)), np.zeros(len(key))
    np.maximum.at(best, j, extra)
    np.maximum.at(time, j, hours)
    d[f"ok{h}"] = ok.copy()
    d[f"open{h}"] = np.bincount(j, minlength=len(key)) > 0
    d[f"gain{h}"] = best
    d[f"net{h}"] = left*d["uy"] - due*d["uz"] + best
    d[f"time{h}"] = left*d["time_y"] - due*d["time_z"] + time
    d[f"win{h}"] = ok & (best > np.maximum(0., d["premium"])) & (d[f"net{h}"] > 0)
    d[f"hours{h}"] = ok & (time > 0) & (d[f"time{h}"] > 0)


def carry(day, key, delta):
    prior = day["closed"].ravel()[key]+day["spoilage"].ravel()[key]
    limit = day["limit"].ravel()[key].astype(float)
    floor = day["floor"].ravel()[key].astype(float)
    old = waste(prior, limit, floor)
    np.testing.assert_allclose(old, day["spoilage"].ravel()[key], rtol=1.e-6)
    return delta + old - waste(prior+delta, limit, floor)


def ledger(days, d, bid):
    today = days[0]
    eff = today["efficiency"].astype(float)
    i, a, y, z = (d[k] for k in ("i", "a", "y", "z"))
    saved, lost = a*GOODS+y, a*GOODS+z
    left, due = d["qty"].copy(), d["debit"].copy()
    d["premium"] = due*d["uz"] - left*d["uy"]
    d["time_y"], d["time_z"] = 1/eff[a, y], 1/eff[a, z]
    funded = room(today["t"], today["meta"], i, lost, True) > due
    ok = ~d["inv"] & (~d["replace"] | (funded & ~d["overlap0"]))
    evaluate(today["strict"], d, left, due, ok, bid, eff, 0)
    ok = (room(today["t"], today["meta"], i, lost, False) > due) & ~d["overlap"]
    ok &= d["inv"] | d["replace"]
    d["funded"] = ok.copy()
    t = today["t"]
    last_touch = np.full(SIZE, -1)
    for k in ("x", "y"):
        np.maximum.at(last_touch, t["actor"]*GOODS+t[k], np.arange(len(t)))
    clean = (last_touch[saved] <= i) & (last_touch[lost] <= i)
    received = np.full(SIZE, -1)
    np.maximum.at(received, (t["actor"]*GOODS+t["x"])[t["inventory"]],
                  np.flatnonzero(t["inventory"]))
    unfilled = received[saved] <= i
    for h in range(1, 4):
        prev, nxt = days[h-1], days[h]
        late, delta1, touched = prev["late"]
        early, delta2, touched2 = nxt["early"]
        ok &= prev["closed"].ravel()[lost]+prev["spoilage"].ravel()[lost] >= due
        left = carry(prev, saved, left)
        due = -carry(prev, lost, -due)
        ok &= (left > 0) & (due > 0) & (np.minimum(late[lost], early[lost]) > due)
        # Exclude histories in which own consumption would absorb the
        # reserve or the alternative payment would displace consumption.
        start = prev["closed"].ravel()+delta1+delta2
        floor = nxt["floor"].ravel()
        stocked = (start[saved] >= floor[saved]) & (start[lost] >= floor[lost]+due)
        stocked &= nxt["opened"].ravel()[lost] >= due
        if h == 1:
            d["transit"] = ok.copy()
            d["own_use"] = ok & (start[saved] < floor[saved])
            d["missing"] = ok & (start[lost] < floor[lost]+due)
            d["no_refill"] = unfilled & ~prev["late_in"][saved] & ~nxt["early_in"][saved]
        ok &= stocked
        clean &= ~(touched[saved] | touched[lost] | touched2[saved] | touched2[lost])
        ok &= nxt["consumer_room"][lost] > due
        d[f"clean{h}"] = clean & ok & ~nxt["consumer_touch"][saved]
        evaluate(nxt["strict"], d, left, due, ok, bid, eff, h)
        ok &= nxt["all_room"][lost] > due
        clean &= ~(nxt["touch"][saved] | nxt["touch"][lost])


def session(name, n):
    d = read(TRACE/name, OUT/name, n)
    t, m = d["t"], d["meta"]
    check_first(t, d["pre"])
    d["strict"] = opportunities(d)
    del d["rows"], d["seller"]
    for k, keep in (("consumer", ~t["inventory"]), ("all", np.ones(len(t), bool))):
        allowed = np.full(SIZE, np.inf)
        sent = t["actor"][keep]*GOODS + t["y"][keep]
        f = m[keep, 3]
        needed = t["y_gross"][keep]*(1+1/3/t["x_net"][keep])
        np.minimum.at(allowed, sent, m[keep, 1]-np.maximum(gate(f), f+needed))
        d[k+"_room"] = allowed
        d[k+"_touch"] = np.isfinite(allowed)
    d["touch"] = d["all_touch"].copy()
    d["touch"][t["actor"]*GOODS+t["x"]] = True
    for k, keep in (("early_in", t["actor"] < t["peer"]), ("late_in", t["actor"] > t["peer"])):
        d[k] = np.zeros(SIZE, bool)
        d[k][(t["peer"]*GOODS+t["y"])[keep]] = True
    return d


def record(days, n, seed, hist, rows, ask, bid):
    cur = days[0]
    t, meta = cur["t"], cur["meta"]
    idx, alt = select(rows)
    inv = t["inventory"]
    spent = last(t, meta)
    skip = np.flatnonzero(spent)
    i = np.r_[idx, skip]
    a, y, x = t["actor"][i], t["y"][i], t["x"][i]
    z = np.r_[alt[:, 2].astype(int), t["x"][skip]]
    replace = np.arange(len(i)) < len(idx)
    assert np.all(spent[idx]) and np.all(y != z) and np.all(t["x_net"][idx] <= alt[:, 8])
    np.testing.assert_array_equal(ask[a[replace], y[replace]], alt[:, 7])
    np.testing.assert_array_equal(ask[a[replace], z[replace]], alt[:, 6])
    give_up = np.where(inv[i], np.minimum(ask[a, x], bid[a, x]), bid[a, x])
    uz = np.where(replace, ask[a, z], give_up).astype(float)
    d = dict(i=i, a=a, y=y, x=x, z=z, inv=inv[i], replace=replace, peer=t["peer"][i],
             other=np.r_[alt[:, 1].astype(int), t["peer"][skip]],
             qty=t["y_gross"][i], debit=np.r_[alt[:, 3], t["x_net"][skip]],
             uy=ask[a, y].astype(float), uz=uz, floor=meta[i, 3],
             cycle=np.full(len(i), n), seed=np.full(len(i), seed),
             cover=np.r_[(alt[:, 4]-alt[:, 5])/alt[:, 3], np.zeros(len(skip))],
             role=np.r_[alt[:, 10], np.zeros(len(skip))],
             exact=np.r_[alt[:, 8] == t["x_net"][idx], np.zeros(len(skip), bool)],
             has_alt=np.r_[np.ones(len(idx), bool), np.isin(skip, idx)])
    for k, g in (("y", y), ("z", z)):
        for f, v in zip(("A", "P", "K"), hist[:, a*GOODS+g], strict=True):
            d[f+k] = v.astype(np.int32)
    # Inventory comes after the actor's consumption purchases. These payments
    # are already observable for inventory decisions, not for earlier ones.
    c = ~inv
    today = np.bincount(t["actor"][c]*GOODS+t["y"][c], minlength=SIZE)
    d["today"] = today[a*GOODS+y]*d["inv"]
    d["same_peer"] = d["peer"] == d["other"]
    exact = rows[:, 8] == t["x_net"][rows[:, 0].astype(int)]
    d["any_exact"] = np.isin(i, rows[exact, 0].astype(int)) & replace
    d["overlap0"] = overlap(t, d, True)
    d["overlap"] = overlap(t, d, False)
    ledger(days, d, bid)
    d["warn"] = warning(cur, d, bid)
    combined(cur, d, bid, np.r_[alt[:, 8], np.zeros(len(skip))])
    counts = np.stack([np.bincount(2*inv[mask].astype(int)+(t["y"][mask] < 8), minlength=4)
                       for mask in (np.ones(len(t), bool), spent, idx)])
    return d, counts


def analyze(seed):
    name = f"{seed}_inventory_bid"
    path = DEST/name
    verified = json.loads((path/"verified.json").read_text())
    hist = experience(TRACE, seed)
    days = deque(session(name, n) for n in range(FIRST, FIRST+4))
    records = []
    summary = []
    for n in range(FIRST, LAST+1):
        quotes = path/f"quotes_{n}.npy"
        assert digest(quotes) == verified["days"][str(n)]["sha256"]
        with np.load(SOURCE/name/f"position_{n}.npz") as f:
            d, counts = record(days, n, seed, hist[n-FIRST], np.load(quotes), f["ask"], f["bid"])
        records.append(d)
        summary.append(counts)
        days.popleft()
        if n < LAST:
            days.append(session(name, n+4))
        if n % 20 == 0:
            print(seed, n, np.sum(d["win1"]), flush=True)
    np.savez(DEST/f"panel_{seed}.npz", counts=np.stack(summary), **concat(records))


if __name__ == "__main__":
    _worker_setup(8)
    with AwakeGuard():
        for seed in SEEDS:
            analyze(seed)
