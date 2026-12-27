"""Four-way overlap and forward tests of persistence and countergood variety."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .acceptance_history import FIRST, LAST, GOODS, SEEDS, digest
    from .analyze_positions import matched
    from .position_forecast import sample, design, fit, predict, assess, TEST, TARGETS
else:
    from acceptance_history import FIRST, LAST, GOODS, SEEDS, digest
    from analyze_positions import matched
    from position_forecast import sample, design, fit, predict, assess, TEST, TARGETS


FIELDS = ("use none fresh_none stranger stranger_none stranger_tight both_new both_new_none "
          "time_none time_new value").split()
FLAGS = [k for k in FIELDS if k not in ("time_none", "time_new", "value")]
LABELS = ("neither", "variety", "persistence", "both")


def load(positions, histories, seed, check):
    path = positions/f"{seed}_inventory_bid"/"holdings.npz"
    extra = histories/f"{seed}.npz"
    if digest(path) != check["panel_sha256"] or digest(extra) != check["history_sha256"]:
        raise ValueError("Histories and observations from different runs")
    with np.load(path) as src, np.load(extra) as h:
        d = {k: z[k] for z in (src, h) for k in z.files}
    if not all(len(v) == check["positions"] for v in d.values()):
        raise ValueError("Incomplete panel")
    return d


def partition(keys, ids):
    code = np.zeros(len(ids), np.int64)
    for k in keys:
        v = k[ids].astype(np.int64)
        v -= v.min(initial=0)
        radix = int(v.max(initial=0))+1
        if code.max(initial=0) > np.iinfo(np.int64).max//radix-1:
            _, code = np.unique(code, return_inverse=True)
        code = code*radix + v
    return np.unique(code, return_inverse=True)[1].ravel()


def overlap(d, mask, factors, persist, variety, fields=FIELDS):
    """Use the same strata and weight for all four cells, not pairwise matches."""
    ids = np.flatnonzero(mask)
    group = partition(factors, ids)
    category = persist[ids].astype(int)*2 + variety[ids]
    freq = np.bincount(group*4+category, minlength=4*(int(group.max(initial=-1))+1)).reshape(-1, 4)
    minimum = freq.min(axis=1)
    out = dict(weight=int(minimum.sum()), strata=int(np.count_nonzero(minimum)))
    for i, label in enumerate(LABELS):
        where = np.flatnonzero(category == i)
        g = group[where]
        w = minimum[g]/freq[g, i]
        pos = ids[where]
        row = dict(n=len(pos), matched=int(np.count_nonzero(w)))
        row["raw"] = {k: float(d[k][pos].sum(dtype=float)) for k in fields}
        row["sum"] = {k: float(w@d[k][pos]) for k in fields}
        out[label] = row
    if out["weight"]:
        out["interaction"] = {k: sum(sign*out[label]["sum"][k] for label, sign in
                                     zip(LABELS, (1, -1, -1, 1), strict=True))/out["weight"]
                              for k in fields}
    return out


def comparisons(d):
    level = lambda v: np.floor(np.log2(np.maximum(1e-8, v))).astype(np.int16)
    n, b, day = d["count"], d["breadth"], d["cycle"]
    role, good = d["role"], d["key"] % GOODS
    paid, cover = np.minimum(3, d["paid"]), level(d["cover"])
    main = [good, role, (day-FIRST)//15, cover, n, b, paid]
    actor = [d["key"], cover, n, b, paid]
    basket = [d["key"]//GOODS, day, role, cover, n, b, paid]
    p, v = d["days"] >= 2, d["kinds"] >= 2
    wide_p, wide_v = d["days"] >= 3, d["kinds"] >= 3
    long_p, long_v = d["blocks"] >= 3, d["kinds20"] >= 3
    long = [good, role, (day-FIRST)//15, cover, d["count20"], d["breadth20"], paid]
    secondary = ["use", "none", "fresh_none", "stranger", "stranger_none", "both_new_none"]
    margin = np.floor(np.clip(np.nan_to_num(d["margin"]), -2, 2)*5)
    results = {}
    for label, mask in (("rare", good < 8), ("other", good >= 8)):
        rows = results[label] = {}
        def test(name, keys, restrict=True, persist=p, variety=v, fields=secondary, eligible=n >= 2):
            rows[name] = overlap(d, mask & eligible & restrict, keys, persist, variety, fields)
        test("main", main, fields=FIELDS)
        test("two", main, n == 2)
        test("many_peers", main, b > 1)
        test("no_paid", main, d["paid"] == 0)
        test("recency", main+[d["lag"]])
        test("value", main+[level(d["value"]), level(d["gross"])])
        test("margin", main+[margin, d["flat"]], np.isfinite(d["margin"]))
        test("actor", actor)
        test("basket", basket)
        test("early", main, day < TEST)
        test("test", main, day >= TEST)
        test("nonoverlap", main, (day-FIRST) % 3 == 0)
        test("week", main, day <= 447, fields=["week", "week_fresh", "week_new"])
        test("distant", main, day >= 395, fields=["distant", "unused"])
        test("frequent", main, n >= 4, wide_p, wide_v, FIELDS)
        test("frequent_recent", main+[d["lag"]], n >= 4, wide_p, wide_v)
        busy = (n >= 10) & (b >= 2)
        every, diverse = d["days"] == 5, d["kinds"] >= 6
        test("busy", main, busy, every, diverse, FIELDS)
        coarse = [good, role, cover, level(n), level(b), paid]
        test("busy_coarse", coarse, busy, every, diverse, FIELDS)
        test("busy_recent", coarse, busy & (d["lag"] == 1), every, diverse)
        test("busy_actor", [d["key"], level(n), level(b)], busy, every, diverse)
        test("busy_fraction", coarse, busy, every, 2*d["kinds"].astype(int) >= np.minimum(n, 29))
        test("busy_merchant", coarse, busy & (role == 11), every, diverse)
        test("long", long, True, long_p, long_v, FIELDS, d["count20"] >= 3)
        test("long_recent", long+[d["lag"], n, b], True, long_p, long_v,
             secondary, d["count20"] >= 3)
    return results


def features(d, idx, history):
    base, _ = design(d, idx, history)
    n = d["count"][idx]
    p, v = d["days"][idx], d["kinds"][idx]
    lag = d["lag"][idx]
    # The primary baseline has all the breadth information in position_forecast.
    control = np.column_stack([base, lag, lag == 1, np.log1p(d["pay_peers"][idx])])
    a = np.column_stack([p, p*p, p >= 2, p/np.maximum(n, 1)])
    k = np.log1p(v)
    b = np.column_stack([k, k*k, v >= 2, v/np.maximum(n, 1)])
    cross = np.column_stack([p*k, (p >= 2) & (v >= 2), (p >= 3) & (v >= 3)])
    return dict(control=control, days=np.column_stack([control, a]),
                kinds=np.column_stack([control, b]), additive=np.column_stack([control, a, b]),
                joint=np.column_stack([control, a, b, cross]))


def paired(d):
    """Test one dimension at a time at fixed levels of the other."""
    good, n, b = d["key"] % GOODS, d["count"], d["breadth"]
    paid = np.minimum(d["paid"], 3)
    cover = np.floor(np.log2(d["cover"]))
    role = d["role"]
    date = d["cycle"]
    base = [good, role, cover, n, b, paid]
    tight = base + [(date-FIRST)//15]
    actor = [d["key"], np.floor(np.log2(np.maximum(1, n))),
             np.floor(np.log2(np.maximum(1, b))), paid]
    high = d["kinds"] >= 6
    every = d["days"] == 5
    results = {}
    for label, group in (("rare", good < 8), ("other", good >= 8)):
        rows = results[label] = {}
        busy = group & (n >= 10) & (b >= 2)
        for key, factors in (("exact", tight), ("pooled", base), ("actor", actor)):
            for name, flag, other in (("variety", high, d["days"]), ("every", every, d["kinds"])):
                rows[key+"_"+name] = matched(d, np.flatnonzero(busy), factors+[other], flag, FLAGS)
        for tag, mask in (("every", every), ("intermittent", ~every),
                          ("merchant", role == 11), ("later", date >= TEST)):
            rows["variety_"+tag] = matched(d, np.flatnonzero(busy & mask),
                                         base+[d["days"]], high, FLAGS)
        for threshold in (4, 5, 7, 8, 10):
            rows[f"kinds_{threshold}"] = matched(d, np.flatnonzero(busy), tight+[d["days"]],
                                                 d["kinds"] >= threshold, FLAGS)
        for tag, extra in (("recency", [d["lag"]]), ("volume", [np.floor(np.log2(d["value"])),
                           np.floor(np.log2(np.maximum(1e-8, d["gross"]))), d["contacts"]//10])):
            rows[tag] = matched(d, np.flatnonzero(busy), base+[d["days"]]+extra, high, FLAGS)
        for tag, flag, other in (("variety", d["kinds"] >= 2, d["days"]),
                                 ("persistence", d["days"] >= 2, d["kinds"])):
            rows["basic_"+tag] = matched(d, np.flatnonzero(group & (n >= 2)),
                                         tight+[other], flag, FLAGS)
    return results


def forward(d, rare):
    idx, history, y = sample(d, rare)
    days = d["cycle"][idx]
    train = days < TEST
    if days[train].max()+2 >= days[~train].min():
        raise ValueError("Training labels extend into test period")
    targets = ("stranger_none", "none", "stranger")
    y = y[:, [TARGETS.index(k) for k in targets]]
    out = dict(training=int(train.sum()), testing=int((~train).sum()))
    for name, x in features(d, idx, history).items():
        model = fit(x[train], y[train])
        probs = predict(x[~train], model)
        rows = out[name] = dict(iterations=model[-1])
        for k, v, pr in zip(targets, y[~train].T, probs.T, strict=True):
            rows[k] = assess(v, pr)
            rows[k]["by_cycle"] = {int(n): assess(v[days[~train] == n], pr[days[~train] == n])
                                    for n in np.unique(days[~train])}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("positions", type=Path)
    p.add_argument("histories", type=Path)
    p.add_argument("task", choices=("comparisons", "forward", "paired"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    checks = json.loads((args.histories/"checks.json").read_text())
    _worker_setup(8)
    with AwakeGuard():
        result = dict(first=FIRST, last=LAST, inputs=checks, task=args.task, arms={})
        for seed in SEEDS:
            panel = load(args.positions, args.histories, seed, checks[str(seed)])
            if args.task == "comparisons":
                r = comparisons(panel)
                print(seed, r["rare"]["main"]["weight"], flush=True)
            elif args.task == "paired":
                r = paired(panel)
                print(seed, r["rare"]["exact_variety"]["weight"], flush=True)
            else:
                r = {}
                for group in ("rare", "other"):
                    r[group] = forward(panel, group == "rare")
                    print(seed, group, r[group]["joint"]["stranger_none"]["logloss"], flush=True)
            result["arms"][seed] = r
            del panel
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
