"""Decision-set and subsequent payment audit for the inventory-bid traces."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .trace_inventory_choices import FIELDS, START, END, STRIDE
else:
    from trace_inventory_choices import FIELDS, START, END, STRIDE


FIRST, LAST = 25, 44
GOODS, AGENTS = 30, 3000
SIZE = GOODS*AGENTS


def history(t):
    """Previous five complete cycles, never the current choice or its aftermath."""
    own = t["actor"]*GOODS+t["y"]
    peer = t["peer"]*GOODS+t["x"]
    count = lambda i, w=None: np.bincount(i, w, minlength=SIZE)
    give = count(own, t["y_gross"]) + count(peer, t["x_gross"])
    net = count(own, t["y_net"]) + count(peer, t["x_net"])
    spending = t["inventory"] == 0
    links = np.unique(own[spending].astype(np.int64)*AGENTS+t["peer"][spending])
    # Reverse exchange in exactly the same physical pair, with fees on both legs.
    # Include previous deals initiated by either party, but only the actor's own receipts.
    reverse = lambda ids, weights=None: np.bincount(ids, weights, minlength=SIZE*GOODS)
    yo, xp = own*GOODS+t["x"], peer*GOODS+t["y"]
    paid = reverse(yo, t["y_gross"]) + reverse(xp, t["x_gross"])
    got = reverse(yo, t["x_net"]) + reverse(xp, t["y_net"])
    return dict(retention=np.divide(net, give, out=np.zeros_like(net), where=give > 0),
                back_rate=np.divide(got, paid, out=np.zeros_like(got), where=paid > 0),
                back_count=reverse(yo)+reverse(xp),
                payments=count(own[spending]), outlets=count(links//AGENTS),
                transfers=count(own)+count(peer))


def future_flows(directory, n, win_ids, winners, trade_type):
    """Match the exact incoming leg. Ignore payments returning to the supplier."""
    results = {}
    for key in ("fifo", "lifo"):
        onward = np.zeros(len(win_ids))
        spent = np.zeros(len(win_ids))
        different = np.zeros(len(win_ids))
        initiator = np.zeros(len(win_ids))
        later = np.zeros(len(win_ids))
        for day in range(n, n+4):
            x = np.load(directory / key / f"{day}.npy", mmap_mode="r")
            x = x[(x["cycle"] - x["age"] == n) & (x["in_id"] % 2 == 1)]
            pos = np.searchsorted(win_ids, x["in_id"])
            ok = win_ids[pos.clip(max=len(win_ids)-1)] == x["in_id"]
            pos, x = pos[ok], x[ok]
            np.testing.assert_array_equal(x["g"], winners["x"][pos])
            np.testing.assert_array_equal(x["b"], winners["actor"][pos])
            np.testing.assert_array_equal(x["a"], winners["peer"][pos])
            if np.any(x["a"] == x["c"]):
                raise ValueError("Same supplier")
            # Odd legs are received by the initiator. Even legs are the
            # initiator's payment. Only stage 0 satisfies own needs directly.
            payment = (x["out_id"] % 2 == 0) & (trade_type[(x["out_id"]-1)//2] == 0)
            q = x["q"]
            np.add.at(onward, pos, q)
            np.add.at(spent, pos, q * payment)
            np.add.at(different, pos, q * payment * (x["paid"] != x["obtained"]))
            active = (x["out_id"] % 2 == 0) & (x["paid"] != x["obtained"])
            np.add.at(initiator, pos, q * active)
            if day > n:
                np.add.at(later, pos, q * active)
        for kind, q in (("relay", onward), ("pay", spent), ("other", different),
                        ("active", initiator), ("later", later)):
            share = q/winners["x_net"]
            if np.any(share > 1+1e-6):
                raise ValueError("Reused units")
            results[key+"_"+kind] = share
    return results


def within_turn(actor, g, idx, chosen):
    last = np.full(SIZE, -1, dtype=int)
    h = actor*GOODS+g
    np.maximum.at(last, h[chosen], idx[chosen])
    return last[h] > idx


def exact_later(actor, g, offer, peer, idx, chosen):
    pair = (actor.astype(np.int64)*GOODS+g)*GOODS+offer
    _, keys = np.unique(pair*AGENTS+peer, return_inverse=True)
    last = np.full(keys.max()+1, -1, dtype=int)
    np.maximum.at(last, keys[chosen], idx[chosen])
    return last[keys] > idx


def spends_later(winners, following):
    """Same actor and good, not necessarily the same units. No lot convention."""
    paid = following[following["inventory"] == 0]
    key = paid["actor"]*GOODS+paid["y"]
    selected = winners["actor"]*GOODS+winners["x"]
    def counts(p, w):
        codes, freq = np.unique(p, return_counts=True)
        i = np.searchsorted(codes, w)
        return np.r_[freq, 0][np.where(np.isin(w, codes), i, len(freq))]
    # Exclude returning to the original supplier OR reacquiring the original payment.
    by_peer = key.astype(np.int64)*AGENTS+paid["peer"]
    from_peer = selected.astype(np.int64)*AGENTS+winners["peer"]
    total = np.bincount(key, minlength=SIZE)[selected]
    peer = counts(by_peer, from_peer)
    same = counts(key*GOODS+paid["x"], selected*GOODS+winners["y"])
    both = counts(by_peer*GOODS+paid["x"], from_peer*GOODS+winners["y"])
    return total-peer-same+both > 0


def compare_pairs(out, label, mask, past, ref):
    """Use one winner vs the mean of eligible rivals within each decision."""
    win = ref[mask]
    stronger = past[win] > past[mask]
    weaker = past[win] < past[mask]
    counts = np.bincount(win)
    weights = 1./counts[win]
    out[label+"_sets"] += int(np.count_nonzero(counts))
    out[label+"_higher"] += float(weights[stronger].sum())
    out[label+"_lower"] += float(weights[weaker].sum())


def decision_stats(rows, t, hist, fate, out, examples=None, n=None):
    r = dict(zip(FIELDS, rows[rows[:, FIELDS.index("q")] > 0].T, strict=True))
    g = r["g"].astype(int)
    idx = r["index"].astype(int)
    actor = t["actor"][idx]
    chosen = t["x"][idx] == g
    win = np.flatnonzero(chosen)
    ref = win[np.cumsum(np.diff(idx, prepend=-1) != 0)-1]
    np.testing.assert_array_equal(idx[ref], idx)
    size = np.bincount(idx)[idx]
    other = ~chosen
    later = within_turn(actor, g, idx, chosen)
    exact = exact_later(actor, g, r["offer"].astype(int), r["peer"].astype(int), idx, chosen)
    if np.any(exact & ~later):
        raise AssertionError("Exact continuation without same good")
    def has(condition):
        return np.bincount(idx, other & condition)[idx] > 0
    rival = has(r["base_q"] > 0)
    same_offer = has((r["base_q"] > 0) & (r["offer"] == r["offer"][ref]))
    h = actor*GOODS+g
    past = hist["payments"][h]
    outlets = hist["outlets"][h]
    transfers = hist["transfers"][h]
    retention = hist["retention"][h]
    cover = r["stock"]/r["need"]
    cost = r["rate"]*r["pay_ask"]
    gain = r["bid"]/cost - 1
    margin = r["ask"]*retention/cost - 1
    flat = r["ask"] == r["bid"]
    gate = r["base_q"] <= 0
    extra = np.maximum(0., 1.-r["base_q"]/r["q"])
    covered = cover >= 1
    known = transfers > 0
    thin = known & (margin <= 0)
    strong = covered & thin & (outlets >= 2) & rival & gate
    pair = h*GOODS+r["offer"].astype(int)
    reverse = hist["back_count"][pair]
    loss = (reverse > 0) & (hist["back_rate"][pair] <= r["rate"])
    test = covered & gate & rival & (outlets >= 2)
    removed = r["no_pay_q"] <= 0
    survivor = has(~removed)
    displaced = removed & survivor
    competing = displaced & has(~removed & (r["offer"] == r["offer"][ref]))
    payment_case = covered & displaced
    own_use = t[t["inventory"] == 0]
    same_day = np.bincount(own_use["actor"]*GOODS+own_use["y"], minlength=SIZE)[h] > 0
    prior_only = payment_case & ~same_day
    alt = (~removed) & (r["offer"] == r["offer"][ref])
    same_peer = alt & (r["peer"] == r["peer"][ref])
    best_survivor = np.maximum.reduceat(np.where(other & ~removed, r["score"], -np.inf),
                                       np.flatnonzero(np.diff(idx, prepend=-1)))
    highest = (~removed) & (r["score"] == np.repeat(best_survivor, size[win]))
    change = np.maximum(0., 1.-r["no_pay_q"]/r["q"])
    if examples is not None:
        # Illustrative cases only. Keep the first qualifying case per seed and type.
        for label, cond in (("rare_paid_later", (g < 8) & (past > 0) & competing),
                            ("no_positive_reverse", loss)):
            if label in examples:
                continue
            matches = np.flatnonzero((prior_only & cond)[win] & fate["spends"])
            if len(matches):
                i = win[matches[0]]
                valid = (idx == idx[i]) & other & ~removed
                if label == "rare_paid_later":
                    valid &= r["offer"] == r["offer"][i]
                j = np.argmax(np.where(valid, r["score"], -np.inf))
                snapshot = lambda p: {key: float(values[p]) for key, values in r.items()}
                examples[label] = dict(cycle=n, actor=int(actor[i]), past_payments=int(past[i]),
                                       past_outlets=int(outlets[i]), chosen=snapshot(i),
                                       feasible_rival=snapshot(j))
    for group, mask in (("all", np.ones(len(g), bool)), ("rare", g < 8), ("common", g >= 8),
                        ("g0", g == 0)):
        s = out.setdefault(group, Counter())
        selected = chosen & mask
        lost = other & mask
        s["alternatives"] += int(mask.sum())
        s["lost_later"] += int((lost & later).sum())
        s["lost_exact_later"] += int((lost & exact).sum())
        s["equal_choice"] += float((1./size[mask]).sum())
        s["gain_negative"] += int((selected & (gain < -1e-6)).sum())
        s["extra_fraction_sum"] += float(extra[selected].sum())
        s["no_pay_reduction_sum"] += float(change[selected].sum())
        s["q_sum"] += float(r["q"][selected].sum())
        s["no_pay_q_sum"] += float(r["no_pay_q"][selected].sum())
        s["no_pay_need_units"] += float(((r["q"]-r["no_pay_q"])/r["need"])[selected].sum())
        s["total_need_units"] += float((r["q"]/r["need"])[selected].sum())
        s["rare_over_common"] += int((selected & (g < 8) & has(g >= 8)).sum())
        s["common_over_rare"] += int((selected & (g >= 8) & has(g < 8)).sum())
        for label, cond in (
                ("chosen", chosen), ("multiple", size > 1), ("covered", covered),
                ("no_pay_removed", removed), ("no_pay_lower", r["no_pay_q"] < r["q"]),
                ("no_pay_higher", r["no_pay_q"] > r["q"]),
                ("no_pay_1pct", change >= .01), ("no_pay_10pct", change >= .10),
                ("no_pay_50pct", change >= .50), ("no_pay_10_prior", ~same_day & (change >= .1)),
                ("no_pay_10_prior_covered", ~same_day & covered & (change >= .1)),
                ("no_pay_10_prior_covered_thin", ~same_day & covered & thin & (change >= .1)),
                ("no_pay_displaced", displaced), ("no_pay_competing", competing),
                ("payment_case", payment_case), ("payment_same", payment_case & competing),
                ("prior_only", prior_only), ("prior_same_offer", prior_only & competing),
                ("prior_same_peer", prior_only & has(same_peer)),
                ("prior_same_peer_not_later", prior_only & has(same_peer & ~exact)),
                ("prior_same_peer_good_not_later", prior_only & has(same_peer & ~later)),
                ("prior_top_later", prior_only & has(highest & later)),
                ("prior_top_exact_later", prior_only & has(highest & exact)),
                ("prior_top_same_offer", prior_only & has(highest & alt)),
                ("prior_top_never", prior_only & ~has(highest & later)),
                ("prior_top_never_thin", prior_only & thin & ~has(highest & later)),
                ("prior_paid", prior_only & (past > 0)), ("prior_many", prior_only & (outlets >= 2)),
                ("prior_thin", prior_only & thin), ("prior_back", prior_only & (reverse > 0)),
                ("prior_loss", prior_only & loss), ("prior_both", prior_only & thin & loss),
                ("prior_big", prior_only & (cover >= 2)),
                ("payment_past", payment_case & (past > 0)),
                ("payment_many", payment_case & (outlets >= 2)),
                ("payment_back", payment_case & (reverse > 0)),
                ("payment_back_loss", payment_case & loss),
                ("payment_thin", payment_case & thin),
                ("payment_flat", payment_case & flat),
                ("payment_producer", payment_case & (r["role"] == 12)),
                ("payment_retailer", payment_case & (r["role"] == 11)),
                ("payment_consumer", payment_case & (r["role"] == 10)),
                ("payment_gate", payment_case & gate),
                ("payment_prior_limited", payment_case & (past > 0) & thin),
                ("twice", cover >= 2), ("flat", flat), ("covered_flat", covered & flat),
                ("experienced", past > 0), ("multiple_outlets", outlets >= 2),
                ("covered_multiple_outlets", covered & (outlets >= 2)),
                ("known", known), ("thin", thin), ("covered_known", covered & known),
                ("covered_thin", covered & thin), ("gate", gate), ("gate_rival", gate & rival),
                ("back_observed", reverse > 0), ("back_loss", loss),
                ("test_observed", test & (reverse > 0)), ("test_loss", test & loss),
                ("test_observed2", test & (reverse >= 2)), ("test_loss2", test & loss & (reverse >= 2)),
                ("strong_observed", strong & (reverse > 0)), ("strong_loss", strong & loss),
                ("gate_rival_same_offer", gate & same_offer), ("covered_gate", covered & gate),
                ("covered_gate_rival", covered & gate & rival),
                ("covered_gate_rival_outlets", covered & gate & rival & (outlets >= 2)),
                ("covered_gate_thin_rival", covered & thin & gate & rival),
                ("covered_gate_rival_none", covered & gate & rival & (past == 0)),
                ("strong", strong), ("strong_same_offer", strong & same_offer),
                ("strong_flat", strong & flat), ("strong_twice", strong & (cover >= 2)),
                ("strong_consumer", strong & (r["role"] == 10)),
                ("strong_merchant", strong & (r["role"] == 11)),
                ("strong_producer", strong & (r["role"] == 12))):
            s[label] += int((selected & cond).sum())
        for label, cond in (("any", chosen), ("gate", gate), ("strong", strong),
                            ("payments", payment_case), ("payment_weak", payment_case & thin),
                            ("payments_prior", prior_only), ("prior_negative", prior_only & loss),
                            ("not_later", prior_only & ~has(highest & later)),
                            ("reduced", change >= .1), ("reduced_prior", ~same_day & covered & (change >= .1)),
                            ("payment_old", payment_case & (past > 0)),
                            ("other_covered", covered & ~removed & survivor),
                            ("test_back_loss", test & loss), ("test_back_profit", test & (reverse > 0) & ~loss),
                            ("all_covered", covered), ("covered_past", covered & (past > 0)),
                            ("covered_no_past", covered & (past == 0)),
                            ("gate_rival_outlets", covered & gate & rival & (outlets >= 2))):
            w = (selected & cond)[win]
            s[label+"_n"] += int(w.sum())
            for key, fraction in fate.items():
                s[label+"_"+key] += float(fraction[w].sum())
                s[label+"_"+key+"_10"] += int((fraction[w] >= .1).sum())
        if group == "g0":
            continue
        same = (other & mask[ref] & mask & covered & covered[ref] & known & known[ref]
                & (r["role"] == r["role"][ref]) & (flat == flat[ref])
                & (np.floor(np.log2(np.maximum(cover, 1))) == np.floor(np.log2(np.maximum(cover[ref], 1))))
                & (np.abs(margin-margin[ref]) <= .05))
        for label, selection in (("open", other & mask[ref]),
                                  ("matched", same),
                                  ("same_offer", same & (r["offer"] == r["offer"][ref])),
                                  ("same_count", same & (transfers == transfers[ref]))):
            compare_pairs(s, label, selection, past, ref)
            compare_pairs(s, label+"_breadth", selection, outlets, ref)


def analyze(root, trace, diversity, arm, cfg):
    result = {}
    examples = {}
    checksum = hashlib.sha256()
    cycles = {}
    for n in range(START, END+1):
        path = trace / arm / f"{n}.npz"
        checksum.update(hashlib.sha256(path.read_bytes()).digest())
        with np.load(path) as data:
            cycles[n] = data["trades"]
    if checksum.hexdigest() != cfg["sha256"]:
        raise ValueError("Trace mismatch")
    trade_type = np.concatenate([t["inventory"] for t in cycles.values()])
    offset = 0
    for n, t in cycles.items():
        if FIRST <= n <= LAST:
            rows = np.load(root / arm / f"{n}.npy")
            if len(rows) != cfg["cycles"][str(n)]["finalists"]:
                raise ValueError("Incomplete decision set")
            chosen = np.flatnonzero((t["inventory"] == 1) & (t["actor"] % STRIDE == (n-1) % STRIDE))
            hist = history(np.concatenate([cycles[i] for i in range(n-5, n)]))
            fate = future_flows(diversity / arm, n, (offset+chosen)*2+1, t[chosen], trade_type)
            future = np.concatenate([cycles[i] for i in range(n+1, n+4)])
            fate["spends"] = spends_later(t[chosen], future)
            daily = {}
            decision_stats(rows, t, hist, fate, daily, examples, n)
            for key, counts in daily.items():
                result.setdefault(key, Counter()).update(counts)
        offset += len(t)
    return result, examples


def report(root, trace, diversity, path):
    config = json.loads((root / "capture.json").read_text())
    hashes = json.loads((diversity / "traces.json").read_text())
    if (config["fields"] != FIELDS or config["stride"] != STRIDE or
            hashes != {k: v["sha256"] for k, v in config["arms"].items()}):
        raise ValueError("Wrong trace or schema")
    out = dict(capture=config, window=[FIRST, LAST], arms={}, examples={})
    for arm, cfg in config["arms"].items():
        print(arm, flush=True)
        out["arms"][arm], out["examples"][arm] = analyze(root, trace, diversity, arm, cfg)
    path.write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "trace", "diversity", "path"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report(args.root, args.trace, args.diversity, args.path)
