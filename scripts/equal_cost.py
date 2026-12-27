"""Equal outlay, same decision. Static one-exchange opportunity sets, not new paths."""
from collections import deque

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import AGENTS, GOODS, SIZE, observe, summarize
from scripts.analyze_positions import counts
from scripts.equal_capture import BEGIN, OUT, SEEDS, TRACE
from scripts.mature_capture import FIRST, LAST, FIELDS


def pairs(rows, t, history):
    """One best scored opposite-breadth finalist per recorded purchase, before outcomes."""
    r = dict(zip(FIELDS, rows[rows[:, FIELDS.index("q")] > 0].T, strict=True))
    g = r["g"].astype(int)
    i = r["index"].astype(int)
    key = t["actor"][i]*GOODS+g
    win = t["x"][i] == g
    ref = np.flatnonzero(win)[np.cumsum(np.diff(i, prepend=-1) != 0)-1]
    np.testing.assert_array_equal(i[ref], i)
    budget = t["y_gross"][i]
    np.testing.assert_allclose(r["q"][win]*r["rate"][win], budget[win], rtol=1e-10)
    wide = history["kinds"][key] >= 6
    ok = (r["stock"] >= r["need"]) & (r["role"] == r["role"][ref])
    ok &= (r["offer"] == r["offer"][ref]) & (budget/r["rate"] >= .5)
    valid = ok & ok[ref] & ~win & (budget <= r["q"]*r["rate"]) & (wide != wide[ref])
    choices = np.flatnonzero(valid)
    rank = choices[np.lexsort((-r["score"][choices], i[choices]))]
    alt = rank[np.unique(i[rank], return_index=True)[1]]
    pick = np.where(wide[alt][:, None], np.c_[alt, ref[alt]], np.c_[ref[alt], alt])
    d = {k: v[pick] for k, v in r.items()}
    for k in ("days", "kinds", "breadth", "count", "paid", "retention", "past_time"):
        d[k] = history[k][key[pick]].astype(float)
    d.update(key=key[pick], chosen=win[pick], qty=budget[pick]/d["rate"])
    return i[alt], d, int(win.sum())


def waste(stock, limit, floor):
    return np.where(stock > 2*np.maximum(floor, limit), .1*(stock-limit), 0.)


def available(cap, rate, ty, held, floor):
    q = np.minimum(cap, (held-floor)*ty/np.maximum(rate, 1.e-6))
    q = (q-1/3).astype(np.float32).astype(float)
    return np.where((held > (floor.astype(np.float32)+np.float32(1))) & (q >= .5), q, 0.)


def expand(keys, lookup):
    """Indices into both arguments for the one-to-many quote join."""
    order = np.argsort(lookup, kind="stable")
    lo, hi = np.searchsorted(lookup[order], keys, side="left"), np.searchsorted(lookup[order], keys, side="right")
    who = np.repeat(np.arange(len(keys)), hi-lo)
    at = np.arange(len(who)) + (lo-np.cumsum(hi-lo)+(hi-lo))[who]
    return who, order[at]


def check_first(t, rows):
    """Reconstruct the first actual consumption exchange in each session."""
    paid = t[~t["inventory"]]
    chosen = paid[np.unique(paid["actor"], return_index=True)[1]]
    def code(a, b, x, y):
        return ((a*AGENTS+b)*GOODS+x)*GOODS+y
    own, peer, x, y = rows[:, :4].astype(np.int64).T
    keys = code(*[chosen[k].astype(np.int64) for k in ("actor", "peer", "x", "y")])
    who, idx = expand(keys, code(own, peer, x, y))
    np.testing.assert_array_equal(who, np.arange(len(chosen)))
    cap, rate, ty, tx, held, floor, _ = rows[idx, 4:].T
    q = available(cap, rate, ty, held, floor)
    np.testing.assert_array_equal(q, chosen["x_net"])
    np.testing.assert_allclose(q/tx, chosen["x_gross"], rtol=1e-7)
    np.testing.assert_allclose(q*rate/ty, chosen["y_gross"], rtol=1e-7)
    return len(chosen)


def options(rows, d, suffix):
    # Both purses start from the same world minus the actually purchased lot.
    # Exclude either supplier and the original payment good from new routes.
    key = d["key"].ravel()
    chosen = d["chosen"].ravel()
    qty = d["qty"].ravel()
    left = d["left"].ravel()
    cost = d["cost"].ravel()/qty
    own, peer, x, y = rows[:, :4].astype(int).T
    cap, rate, ty, tx, held, floor, eff = rows[:, 4:].T
    labels = own*GOODS+y
    slot = own*GOODS+x
    base_q = available(cap, rate, ty, held, floor)
    # Distinct available payment goods for each actual need. If the chosen
    # balance is reduced, all offers on that balance must be recomputed.
    can = np.zeros((SIZE, GOODS), bool)
    good = base_q > 0
    can[slot[good], y[good]] = True
    who, idx = expand(key, labels)
    old = held[idx]-chosen[who]*left[who]
    q0 = available(cap[idx], rate[idx], ty[idx], old, floor[idx])
    q1 = available(cap[idx], rate[idx], ty[idx], old+left[who], floor[idx])
    # Compute any available substitutes in the shared background, including
    # suppliers that cannot themselves qualify as a new intermediation route.
    winner = np.where(chosen, key, key[np.arange(len(key)) ^ 1]) % GOODS
    old_usable = np.zeros((len(key), GOODS), bool)
    old_usable[who[q0 > 0], x[idx[q0 > 0]]] = True
    rivals = can.sum(axis=1)[slot[idx]] - can[slot[idx], winner[who]]
    win_idx = np.where(chosen[who], who, who ^ 1)
    rivals += old_usable[win_idx, x[idx]]
    useful = (q1 > q0) & (peer[idx] != d["peer"].ravel()[who])
    useful &= (peer[idx] != d["peer"].ravel()[who ^ 1]) & (x[idx] != d["offer"].ravel()[who])
    # If the baseline can already fund part, only charge the extra amount.
    extra = (q1-q0).clip(min=0)
    hours = extra/eff[idx]
    paid = extra*rate[idx]/ty[idx]
    gain = hours - paid*cost[who]
    for k, vals in (("gain", gain), ("strict", np.where(rivals == 0, gain, 0.)),
                    ("possible", hours)):
        best = np.zeros(len(key))
        np.maximum.at(best, who[useful], vals[useful])
        d[k+suffix] = best.reshape(-1, 2)


def purse(rows, d, remaining):
    """Conditional purchasing power, not increment over existing holdings."""
    a, b, x, y = rows[:, :4].astype(int).T
    who, idx = expand(d["key"].ravel(), a*GOODS+y)
    peer = d["peer"].ravel()
    keep = (b[idx] != peer[who]) & (b[idx] != peer[who ^ 1])
    keep &= x[idx] != d["offer"].ravel()[who]
    who, idx = who[keep], idx[keep]
    cap, rate, ty, tx, _, floor, eff = rows[idx, 4:].T
    q = available(cap, rate, ty, floor + remaining.ravel()[who], floor)
    value = q/eff
    debit = q*rate/ty
    cost = d["cost"].ravel()[who]/d["qty"].ravel()[who]
    net = value-debit*cost
    # One exchange at most. When the remaining lot is worth half of cost,
    # the charge for using it is also half its original cost.
    metrics = dict(replace=value, benefit=net, half=value-.5*debit*cost,
                   private=value-debit*d["rate"].ravel()[who]*d["pay_ask"].ravel()[who])
    result = {}
    for k, v in metrics.items():
        best = np.zeros(d["key"].size)
        np.maximum.at(best, who, v)
        result[k] = best.reshape(-1, 2)
    return result


def purchasing_power(d, days):
    # Proportional carrying cost at actual realized rates, same convention for
    # both products, not a second application of marginal threshold losses.
    remaining = d["qty"].copy()
    for h, day in enumerate(days[:-1], 1):
        closing = day["closed"].ravel()[d["key"]]
        spoiled = day["spoilage"].ravel()[d["key"]].astype(float)
        remaining *= 1-spoiled/np.maximum(closing+spoiled, 1.e-12)
        outcome = purse(days[h]["pre"], d, remaining)
        loss = 1-remaining/d["qty"]
        # If liquidated early, the used part no longer spoils. The primary
        # endpoint is the first session; three-session values are best-of
        # snapshots net of carrying to that date, not realized profits.
        for k, v in outcome.items():
            if h == 1:
                d[k+"1"] = v
            d[k+"3"] = np.maximum(d.get(k+"3", 0), v)
        net = np.where(outcome["benefit"] > 0, outcome["benefit"]-loss*d["cost"], -np.inf)
        if h == 1:
            d["best3"] = net
        else:
            d["best3"] = np.maximum(d["best3"], net)
        if h == 1:
            d["carry1"] = loss
            d["residual1"] = purse(days[h]["rows"], d, remaining)["benefit"]
        d["carry3"] = loss
    d["best3"] = np.maximum(d["best3"], -d["carry3"]*d["cost"])


def flows(t, meta, before):
    # Any intervening receipt or debit is flagged for a stricter subsample.
    a, b = t["actor"], t["peer"]
    assert np.all(np.diff(a) >= 0)
    take = (a < b) if before else (a > b)
    sent = b[take]*GOODS+t["x"][take]
    got = b[take]*GOODS+t["y"][take]
    room = np.full(SIZE, np.inf)
    np.minimum.at(room, sent, meta[take, 2]-np.maximum(
        t["x_gross"][take]+meta[take, 4], (meta[take, 4].astype(np.float32)+1).astype(float)))
    delta = counts(got, t["y_net"][take])-counts(sent, t["x_gross"][take])
    return room, delta, counts(np.r_[sent, got]) > 0


def funded(t, meta, indices, key, qty):
    """Even later own debits must leave the required reserve without this lot."""
    inventory = np.flatnonzero(t["inventory"])
    sent = t["actor"][inventory]*GOODS+t["y"][inventory]
    who, row = expand(key, sent)
    later = inventory[row] > indices[who]
    who, idx = who[later], inventory[row[later]]
    floor = meta[idx, 3]
    held = meta[idx, 1]-qty[who]
    ok = (held > floor.astype(np.float32)+1) & (held-t["y_gross"][idx] >= floor)
    return np.bincount(who[~ok], minlength=len(key)) == 0


def record(n, current, nxt, history, trace):
    t, meta = current["t"], current["meta"]
    i, d, nwin = pairs(np.load(trace/f"options_{n}.npy"), t, history)
    key, chosen = d["key"], d["chosen"]
    a = t["actor"][i]
    eff = current["efficiency"][a, t["y"][i]]
    d["cost"] = np.broadcast_to((t["y_gross"][i]/eff)[:, None], key.shape)
    d["margin"] = d["ask"]*d["retention"]/(d["rate"]*d["pay_ask"])-1
    d["cover"] = d["stock"]/d["need"]
    d["multiple"] = d["qty"]/d["need"]
    d["pressure"] = (d["stock"]+d["qty"])/np.maximum(d["limit"], 1.)
    # Only use cases where earlier trades could still be funded and own
    # consumption would still have been covered in the common background.
    own_key = t["actor"]*GOODS
    last = np.full(SIZE, -1)
    for k in ("x", "y"):
        np.maximum.at(last, own_key+t[k], np.arange(len(t)))
    clean = last[key] <= i[:, None]
    prior = current["closed"].ravel()[key]+current["spoilage"].ravel()[key]
    bg = prior-d["qty"]*chosen
    limit = current["limit"].ravel()[key].astype(float)
    floor = current["floor"].ravel()[key].astype(float)
    np.testing.assert_allclose(floor, d["need"])
    np.testing.assert_allclose(waste(prior, limit, floor), current["spoilage"].ravel()[key], rtol=1e-6)
    loss = waste(bg+d["qty"], limit, floor)-waste(bg, limit, floor)
    left = d["qty"]-loss
    d["loss"], d["left"] = loss/d["qty"], left
    back, delta1, touched = current["late"]
    early, delta2, touched2 = nxt["early"]
    floor2 = nxt["floor"].ravel()[key]
    before = current["closed"].ravel()[key]+delta1[key]+delta2[key]
    # The simulation sometimes consumes just base need below 1.05. Requiring
    # full effective need here is conservative and independent of later bids.
    valid = (left > 0) & (before-left*chosen >= floor2)
    valid &= (~chosen | (np.minimum(back[key], early[key]) > left))
    enough = funded(t, meta, i, key[chosen], d["qty"][chosen])
    d["funded"] = valid & enough[:, None]
    valid &= clean
    d["clean"] = ~touched[key] & ~touched2[key]
    d["valid"] = valid
    d["cycle"] = np.full_like(key, n)
    d["actor"] = np.broadcast_to(a[:, None], key.shape)
    d["index"] = np.broadcast_to(i[:, None], key.shape)
    d["open"] = nxt["opened"].ravel()[key]
    options(nxt["pre"], d, "")
    options(nxt["rows"], d, "_post")
    d["post_ok"] = d["funded"] & (d["open"] >= left*chosen)
    use = ~nxt["t"]["inventory"]
    z = nxt["t"][use]
    d["post_ok"] &= counts(z["actor"]*GOODS+z["y"])[key] == 0
    d["pivotal"] = np.zeros_like(chosen)
    for h in range(1, 4):
        with np.load(trace/f"uses_{n+h}.npz") as f:
            origin = f["origins"]
            relevant = (origin[:, 0] == n) & (origin[:, 2] == 0) & (f["lot_best"] == 0)
            d["pivotal"] |= chosen & np.isin(i, origin[relevant, 1])[:, None]
    return d, nwin


def read(trace, dest, n):
    with np.load(trace/f"trade_{n}.npz") as f:
        t = f["trades"]
    with np.load(dest/f"q_{n}.npz") as f, np.load(dest/f"pre_{n}.npz") as p:
        s = dict(t=t, pre=p["rows"], floor=p["floor"], seller=p["seller"],
                 **{k: f[k] for k in f.files})
    s["late"] = flows(t, s["meta"], False)
    s["early"] = flows(t, s["meta"], True)
    return s


def analyze(seed):
    name = f"{seed}_inventory_bid"
    trace, dest = TRACE/name, OUT/name
    past = deque(maxlen=5)
    dates = np.zeros(AGENTS**2, np.int16)
    swaps = np.zeros(SIZE*GOODS, np.int16)
    out, nwin, first_checks = [], 0, 0
    days = deque(read(trace, dest, n) for n in range(BEGIN, BEGIN+4))
    for n in range(BEGIN, LAST+1):
        current, nxt = days[0], days[1]
        t = current["t"]
        first_checks += check_first(t, current["pre"])
        if n >= FIRST:
            history = summarize(past)
            for k in ("paid", "gross", "net", "hours"):
                history[k] = sum(v[k] for v in past)
            history["retention"] = np.divide(history["net"], history["gross"],
                                             out=np.zeros(SIZE), where=history["gross"] > 0)
            history["past_time"] = history["hours"]/np.maximum(history["gross"], 1.e-12)
            d, decisions = record(n, current, nxt, history, trace)
            purchasing_power(d, list(days))
            out.append(d)
            nwin += decisions
        day = observe(t, n, dates, swaps)
        keys = np.r_[t["actor"]*GOODS+t["y"], t["peer"]*GOODS+t["x"]]
        # Value the countergood at the sender's own production time. Use
        # the previous period's observed efficiency, never a later skill.
        eff = current["efficiency"]
        hours = np.r_[t["x_net"]/eff[t["actor"], t["x"]], t["y_net"]/eff[t["peer"], t["y"]]]
        day.update(paid=counts(day["used"]), gross=counts(keys, np.r_[t["y_gross"], t["x_gross"]]),
                   net=counts(keys, np.r_[t["y_net"], t["x_net"]]), hours=counts(keys, hours))
        past.append(day)
        days.popleft()
        if n < LAST:
            days.append(read(trace, dest, n+4))
    panel = {k: np.concatenate([r[k] for r in out]) for k in out[0]}
    np.savez(OUT/f"pairs_{seed}.npz", decisions=nwin, checked=first_checks, **panel)
    print(seed, nwin, len(panel["valid"]), panel["valid"].all(axis=1).sum(), flush=True)


if __name__ == "__main__":
    _worker_setup(8)
    with AwakeGuard():
        for seed in SEEDS:
            analyze(seed)
