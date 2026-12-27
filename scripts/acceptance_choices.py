"""Did actual stock choices favor more persistent and diverse payment goods?"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .acceptance_joint import load, FIRST, LAST, GOODS, SEEDS
    from .analyze_inventory_choices import compare_pairs, FIELDS, SIZE
else:
    from acceptance_joint import load, FIRST, LAST, GOODS, SEEDS
    from analyze_inventory_choices import compare_pairs, FIELDS, SIZE


def compare(rows, t, d, start, stop, out):
    r = dict(zip(FIELDS, rows[rows[:, FIELDS.index("q")] > 0].T, strict=True))
    g = r["g"].astype(int)
    i = r["index"].astype(int)
    key = t["actor"][i]*GOODS+g
    winner = t["x"][i] == g
    win = np.flatnonzero(winner)
    ref = win[np.cumsum(np.diff(i, prepend=-1) != 0)-1]
    np.testing.assert_array_equal(i[ref], i)
    out["decisions"] += len(win)
    loc = np.full(SIZE, -1, int)
    loc[d["key"][start:stop]] = np.arange(start, stop)
    offset = loc[key]
    valid = (offset >= 0) & (r["stock"] >= r["need"]) & (g < 8)
    offset = np.maximum(offset, 0)
    alt = np.flatnonzero(valid & valid[ref] & ~winner)
    chosen = ref[alt]
    c, a = offset[chosen], offset[alt]
    def same(k):
        return k[chosen] == k[alt]
    similar = (same(r["role"]) & same(np.floor(np.log2(np.maximum(1, r["stock"]/r["need"]))))
               & same(r["bid"] == r["ask"]))
    # Approximate resale margin at this particular acquisition quote.
    # The caller provides the trailing retention ratio separately.
    rate = d["retention"][key]
    margin = r["ask"]*rate/(r["rate"]*r["pay_ask"])-1
    similar &= np.abs(margin[chosen]-margin[alt]) <= .05
    level = lambda v: np.floor(np.log2(np.maximum(1, v)))
    n, b = d["count"], d["breadth"]
    comparable = (similar & (n[c] >= 2) & (n[a] >= 2) & (level(n[c]) == level(n[a]))
                  & (level(b[c]) == level(b[a])))
    busy = comparable & (n[c] >= 10) & (n[a] >= 10) & (b[c] >= 2) & (b[a] >= 2)
    same_dates = d["days"][c] == d["days"][a]
    exact = comparable & (n[c] == n[a]) & (b[c] == b[a])
    for tag, cond in (("matched", comparable), ("exact", exact), ("busy", busy),
                      ("busy_days", busy & same_dates), ("busy_offer", busy & same(r["offer"]))):
        mask = np.zeros(len(i), bool)
        mask[alt[cond]] = True
        for label in ("days", "kinds"):
            compare_pairs(out, tag+"_"+label, mask, d[label][offset], ref)
        both = (d["days"][offset] == 5) & (d["kinds"][offset] >= 6)
        compare_pairs(out, tag+"_both", mask, both, ref)


def analyze(trace, d):
    out = Counter()
    gross, net = np.zeros(SIZE), np.zeros(SIZE)
    cache = {}
    for n in range(FIRST-5, LAST+1):
        with np.load(trace/f"trade_{n}.npz") as f:
            t = f["trades"]
        if n >= FIRST:
            start, end = np.searchsorted(d["cycle"], [n, n+1])
            d["retention"] = np.divide(net, gross, out=np.zeros_like(net), where=gross > 1e-6)
            compare(np.load(trace/f"options_{n}.npy"), t, d, start, end, out)
            v, w = cache.pop(n-5)
            gross -= v
            net -= w
        keys = np.r_[t["actor"]*GOODS+t["y"], t["peer"]*GOODS+t["x"]]
        v = np.bincount(keys, weights=np.r_[t["y_gross"], t["x_gross"]], minlength=SIZE)
        w = np.bincount(keys, weights=np.r_[t["y_net"], t["x_net"]], minlength=SIZE)
        cache[n] = v, w
        gross += v
        net += w
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trace", "positions", "histories", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    checks = json.loads((args.histories/"checks.json").read_text())
    _worker_setup(8)
    with AwakeGuard():
        result = dict(inputs=checks, arms={})
        for seed in SEEDS:
            panel = load(args.positions, args.histories, seed, checks[str(seed)])
            result["arms"][seed] = analyze(args.trace/f"{seed}_inventory_bid", panel)
            print(seed, result["arms"][seed]["decisions"], flush=True)
            del panel
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
