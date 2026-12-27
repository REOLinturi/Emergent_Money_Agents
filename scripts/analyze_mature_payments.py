"""Join pre-purchase information and later consumption, without feeding outcomes back."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .mature_capture import BEGIN, END, FIRST, LAST, SEEDS, FIELDS
    from .analyze_inventory_choices import spends_later, compare_pairs, GOODS, SIZE, AGENTS
    from .payment_lots import picks
else:
    from mature_capture import BEGIN, END, FIRST, LAST, SEEDS, FIELDS
    from analyze_inventory_choices import spends_later, compare_pairs, GOODS, SIZE, AGENTS
    from payment_lots import picks


def signals(past, binding):
    mine = past["actor"]*GOODS + past["y"]
    peer = past["peer"]*GOODS + past["x"]
    paid = mine[~past["inventory"]]
    def count(k, weights=None):
        return np.bincount(k, weights=weights, minlength=SIZE)
    give = count(mine, past["y_gross"]) + count(peer, past["x_gross"])
    net = count(mine, past["y_net"]) + count(peer, past["x_net"])
    direct = mine.astype(np.int64)*AGENTS + past["peer"]
    inverse = peer.astype(np.int64)*AGENTS + past["actor"]
    return dict(paid=count(paid), binding=count(paid[binding]),
                receivers=np.unique(np.r_[direct, inverse]),
                routes=np.unique(np.r_[direct*GOODS+past["x"], inverse*GOODS+past["y"]]),
                sold=count(mine) + count(peer),
                retention=np.divide(net, give, out=np.zeros_like(net), where=give > 0))


def new_outlet(actor, product, peer, receivers):
    return ~np.isin((actor.astype(np.int64)*GOODS+product)*AGENTS+peer, receivers)


def new_route(actor, product, peer, received, routes):
    key = (actor.astype(np.int64)*GOODS+product)*AGENTS+peer
    return ~np.isin(key*GOODS+received, routes)


def outcomes(path, n, t, idx, change, examples, receivers=(), routes=(), strict=()):
    """One vote per acquisition, not per payment or per unit."""
    out = {p+k: np.zeros(len(idx), bool) for p in ("", "inc_") for k in (
        "residual", "cut", "no_full", "no_mix", "none", "novel_none", "route_none", "intact_none",
        "dearer", "tight", "new_short")}
    lookup = np.full(len(t), -1, int)
    lookup[idx] = np.arange(len(idx))
    for day in range(n+1, n+4):
        with np.load(path/f"uses_{day}.npz") as z:
            orig = z["origins"]
            r = {k: z[k] for k in ("actor", "peer", "x", "y", "removed", "retained", "lot_best", "lot_sum",
                                   "lot_cost", "q", "cost", "spare", "time", "ids")}
        subset = (orig[:, 0] == n)
        ids = orig[subset, 1].astype(int)
        pos = lookup[ids]
        if (pos < 0).any():
            raise AssertionError("Mismatched acquisition index")
        np.testing.assert_array_equal(t["actor"][ids], r["actor"][subset])
        np.testing.assert_array_equal(t["x"][ids], r["y"][subset])
        increment = orig[subset, 2].astype(bool)
        amount = t["x_net"][ids]
        np.testing.assert_array_equal(np.where(increment, change[pos], amount), orig[subset, 3])
        eligible = (t["peer"][ids] != r["peer"][subset]) & (t["y"][ids] != r["x"][subset])
        cut = r["retained"][subset] < r["q"][subset]
        full = r["lot_best"][subset] >= r["q"][subset]
        none = r["lot_best"][subset] == 0
        dearer = full & cut & (r["lot_cost"][subset] > r["cost"][subset]*(1+1e-8))
        tight = none & (r["time"][subset] > r["spare"][subset])
        novel = new_outlet(r["actor"][subset], r["y"][subset], r["peer"][subset], receivers)
        route = new_route(r["actor"][subset], r["y"][subset], r["peer"][subset], r["x"][subset], routes)
        flags = dict(residual=eligible, cut=cut, no_full=~full, no_mix=r["lot_sum"][subset] < r["q"][subset],
                     novel_none=novel & none, route_none=route & none,
                     none=none, intact_none=none & (r["removed"][subset] == orig[subset, 3]),
                     dearer=dearer, tight=tight, new_short=tight & (r["spare"][subset] >= 0))
        effect = increment | (change[pos] == amount)
        for j in np.flatnonzero(eligible & effect & none & np.isin(ids, strict)):
            use = np.flatnonzero(subset)[j]
            examples.setdefault("strict_chain", []).append(dict(
                start=n, purchase=int(ids[j]), good=int(t["x"][ids[j]]),
                original=int(t["y"][ids[j]]), supplier=int(t["peer"][ids[j]]),
                whole=float(amount[j]), end=day, new_outlet=bool(novel[j]), new_route=bool(route[j]),
                **{k: float(v[use]) for k, v in r.items()}))
        for key, cond in flags.items():
            out[key][pos[eligible & ~increment & cond]] = True
            out["inc_"+key][pos[eligible & effect & cond]] = True
        for key, cond in (("binding", none), ("incomplete", ~full), ("price", dearer)):
            for label, rare in (("rare", True), ("common", False)):
                tag = label+"_"+key
                if tag in examples:
                    continue
                m = np.flatnonzero(eligible & effect & cond & ((t["x"][ids] < 8) == rare))
                if len(m):
                    j = m[0]
                    use = np.flatnonzero(subset)[j]
                    examples[tag] = dict(start=n, purchase=int(ids[j]), good=int(t["x"][ids[j]]),
                                         original=int(t["y"][ids[j]]), supplier=int(t["peer"][ids[j]]),
                                         whole=float(amount[j]), increment=float(change[pos[j]]),
                                         end=day, **{k: float(v[use]) for k, v in r.items()})
    for k in ("none", "no_full", "cut", "no_mix"):
        if (out["inc_"+k] & ~out[k]).any():
            raise AssertionError("A smaller withdrawal had a larger effect")
    return out


def decisions(path, n, t, hist, future, pairs, examples):
    rows = np.load(path/f"options_{n}.npy")
    r = dict(zip(FIELDS, rows[rows[:, FIELDS.index("q")] > 0].T, strict=True))
    i = r["index"].astype(int)
    g = r["g"].astype(int)
    a = t["actor"][i]
    h = a*GOODS + g
    chosen = t["x"][i] == g
    win = np.flatnonzero(chosen)
    ref = win[np.cumsum(np.diff(i, prepend=-1) != 0)-1]
    np.testing.assert_array_equal(i[ref], i)
    covered = r["stock"] >= r["need"]
    cost = r["rate"]*r["pay_ask"]
    cover = r["stock"]/r["need"]
    margin = r["ask"]*hist["retention"][h]/cost - 1
    flat = r["ask"] == r["bid"]
    past, binding, sold = (hist[k][h] for k in ("paid", "binding", "sold"))
    own = t[~t["inventory"]]
    today = np.bincount(own["actor"]*GOODS + own["y"], minlength=SIZE)[h] > 0
    eligible = (covered & (sold > 0))
    same = (~chosen & eligible & eligible[ref] & (r["role"] == r["role"][ref]) & (flat == flat[ref])
            & (np.floor(np.log2(np.maximum(cover, 1))) == np.floor(np.log2(np.maximum(cover[ref], 1))))
            & (np.abs(margin-margin[ref]) <= .05))
    similar = (same & ~today & ~today[ref] &
               (np.floor(np.log2(np.maximum(1, sold))) == np.floor(np.log2(np.maximum(1, sold[ref])))))
    rare = g < 8
    for name, mask in (("all", np.ones(len(i), bool)), ("rare", rare), ("common", ~rare)):
        results = pairs.setdefault(name, Counter())
        for label, cond in (("matched", same), ("volume", similar),
                            ("same_offer", similar & (r["offer"] == r["offer"][ref]))):
            m = mask & mask[ref] & cond
            compare_pairs(results, label+"_paid", m, past, ref)
            compare_pairs(results, label+"_binding", m & (past == past[ref]) & (past > 0), binding, ref)
    idx = i[win]
    diff = np.maximum(0., r["q"][win] - r["no_pay_q"][win])
    allowed = covered[win]
    strict = np.isin(idx, picks(rows, t))
    if (strict & (~allowed | today[win] | (r["no_pay_q"][win] > 0))).any():
        raise AssertionError("Wrong strict case")
    future_spend = spends_later(t[idx], future)
    novel = new_outlet(future["actor"], future["y"], future["peer"], hist["receivers"])
    new_spend = spends_later(t[idx], future[novel])
    route = new_route(future["actor"], future["y"], future["peer"], future["x"], hist["routes"])
    result = dict(cycle=np.full(len(win), n), index=idx, actor=a[win], good=g[win],
                  offer=r["offer"][win].astype(int), role=r["role"][win].astype(int),
                  paid=past[win], binding=binding[win], sold=sold[win], today=today[win],
                  qty=r["q"][win], need=r["need"][win], value=cost[win]*r["q"][win],
                  margin=margin[win], cover=cover[win], flat=flat[win],
                  change=diff, strict=strict, covered=allowed, spend=future_spend, new_spend=new_spend,
                  route_spend=spends_later(t[idx], future[route]),
                  gate=r["no_pay_q"][win] == 0, local_gate=r["base_q"][win] == 0)
    for k, v in outcomes(path, n, t, idx[allowed], diff[allowed], examples,
                         hist["receivers"], hist["routes"], idx[strict]).items():
        result[k] = np.zeros(len(win), bool)
        result[k][allowed] = v
    if np.any(result["residual"] & ~future_spend) or np.any(result["novel_none"] & ~new_spend):
        raise AssertionError("Not a payment to a different partner for a different product")
    if np.any(result["novel_none"] & ~result["route_none"]) or np.any(new_spend & ~result["route_spend"]):
        raise AssertionError("A new receiver cannot have traded the exact pair")
    return result


def collect(path, expected, tracked):
    cache, days, pairs, examples = {}, [], {}, {}
    for n in range(FIRST, LAST+1):
        for day in range(n-5, n+4):
            if day not in cache:
                with np.load(path/f"trade_{day}.npz") as f:
                    cache[day] = (f["trades"], f["good_none"])
        hist = signals(*(np.concatenate(x) for x in zip(*(cache[d] for d in range(n-5, n)))))
        future = np.concatenate([cache[d][0] for d in range(n+1, n+4)])
        sample = decisions(path, n, cache[n][0], hist, future, pairs, examples)
        if (len(sample["index"]) != expected[str(n)]["decisions"]
                or sample["covered"].sum() != tracked[str(n)]["covered"]):
            raise AssertionError((path, n, "incomplete sample"))
        days.append(sample)
        del cache[n-5]
    data = {k: np.concatenate([d[k] for d in days]) for k in days[0]}
    np.savez(path/"decisions.npz", **data)
    return data, pairs, examples


COUNTS = ("covered strict gate local_gate spend new_spend route_spend residual cut no_full no_mix none "
          "novel_none route_none intact_none dearer tight new_short inc_cut inc_no_full inc_no_mix inc_none "
          "inc_route_none inc_novel_none inc_dearer inc_new_short").split()


def counts(d, mask):
    r = {k: int(d[k][mask].sum()) for k in COUNTS}
    delta = d["change"][mask]/d["qty"][mask]
    r.update(n=int(mask.sum()), actors=len(np.unique(d["actor"][mask])),
             affected=int((delta > 0).sum()), ten_pct=int((delta >= .1).sum()),
             fraction_sum=float(delta.sum()), binding_past=int((d["binding"][mask] > 0).sum()))
    return r


def balance(d, mask, features, treatment, outcomes):
    """Standardize both groups to the same distribution of overlapping histories."""
    keys = np.stack([x[mask] for x in features], axis=1).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    which = treatment[mask]
    cells = [np.bincount(group, weights=(which == b).astype(float)) for b in (False, True)]
    w = np.minimum(*cells)
    result = dict(strata=int((w > 0).sum()), weight=int(w.sum()))
    for b, label in enumerate(("without", "with")):
        m = which == b
        weights = w[group[m]]/cells[b][group[m]]
        row = dict(n=int(np.count_nonzero(weights)))
        for k in outcomes:
            row[k] = float(np.sum(d[k][mask][m]*weights))
        result[label] = row
    return result


def compare(d, mask):
    mask = mask & d["covered"] & ~d["today"]
    levels = lambda x: np.floor(np.log2(np.maximum(1e-8, x)))
    controls = [d["good"], d["role"], (d["cycle"]-FIRST)//20, levels(d["cover"]),
                levels(1+d["sold"]), levels(d["value"]), d["flat"],
                np.clip(np.floor(d["margin"]*10), -5, 5)]
    forecasts = ("spend", "new_spend", "route_spend", "cut", "no_full", "none", "novel_none",
                 "route_none", "dearer")
    signals = mask & (d["paid"] > 0)
    return dict(paid=balance(d, mask, controls, d["paid"] > 0, forecasts),
                pre_only=balance(d, mask, [d["good"], d["role"], (d["cycle"]-FIRST)//20,
                                          levels(d["cover"]), levels(1+d["sold"]), d["flat"]],
                                 d["paid"] > 0, forecasts),
                binding=balance(d, signals, controls+[d["paid"]], d["binding"] > 0, forecasts),
                same_person=balance(d, mask, [d["actor"], d["good"]], d["paid"] > 0, forecasts),
                same_person_binding=balance(d, signals, [d["actor"], d["good"], d["paid"]],
                                            d["binding"] > 0, forecasts),
                changed=balance(d, signals, controls+[d["paid"]], d["change"] > 0, forecasts))


def summarize(d):
    results = {}
    all_rows = np.ones(len(d["good"]), bool)
    for label, m in (("all", all_rows), ("rare", d["good"] < 8), ("common", d["good"] >= 8),
                     ("g0", d["good"] == 0)):
        open_lot = m & d["covered"]
        prior = open_lot & ~d["today"]
        had = d["paid"] > 0
        binding = d["binding"] > 0
        changed = d["change"] > 0
        result = {}
        for tag, mask in (("all", m), ("covered", open_lot), ("strict", m & d["strict"]),
                          ("previous", open_lot & had), ("no_previous", open_lot & ~had),
                          ("strict_weak", m & d["strict"] & (d["margin"] <= 0) & (d["sold"] > 0)),
                          ("strict_profit", m & d["strict"] & (d["margin"] > 0) & (d["sold"] > 0)),
                          ("strict_recent", m & d["strict"] & had),
                          ("strict_binding", m & d["strict"] & binding),
                          ("prior", prior), ("not_paid", prior & ~had),
                          ("paid", prior & had), ("binding", prior & binding),
                          ("other_pay", prior & had & ~binding), ("affected", prior & changed),
                          ("changed_past", prior & had & changed),
                          ("same_size", prior & had & ~changed),
                          ("substantial", prior & (d["change"] >= .1*d["qty"]))):
            result[tag] = counts(d, mask)
        if label in ("rare", "common"):
            result["matched"] = compare(d, m)
        results[label] = result
    return results


def run(root, out):
    manifest = json.loads((root/"capture.json").read_text())
    tracking = json.loads((root/"lots.json").read_text())
    result = dict(capture=manifest, tracking=tracking, period=[FIRST,LAST], arms={})
    for key in manifest["arms"]:
        expected = manifest["arms"][key]["counts"]
        tracked = tracking["arms"][key]
        d, pairs, examples = collect(root/f"{key}_inventory_bid", expected, tracked)
        result["arms"][key] = dict(pairs=pairs, examples=examples, groups=summarize(d), windows={})
        for lo, hi in [(380,399), (400,424), (425,450), (391,400), (416,425)]:
            inside = (d["cycle"] >= lo) & (d["cycle"] <= hi)
            result["arms"][key]["windows"][f"{lo}_{hi}"] = {
                tag: dict(all=counts(d, m & inside), strict=counts(d, m & inside & d["strict"]),
                          covered=counts(d, m & inside & d["covered"]),
                          prior=counts(d, m & inside & d["covered"] & ~d["today"]))
                for tag, m in (("rare", d["good"] < 8), ("common", d["good"] >= 8))}
        print(key, result["arms"][key]["groups"]["rare"]["strict"], flush=True)
    out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    from emergent_money.agent_wave_probe import _worker_setup
    from emergent_money.power_guard import AwakeGuard
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    _worker_setup(8)
    with AwakeGuard():
        run(**vars(p.parse_args()))
