"""Paired, forward-only tests on observable stock and payment experience."""
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.equal_capture import SEEDS
from scripts.necessity_forecast import concat, subset
from scripts.position_forecast import fit, predict
from scripts.reserve_capture import DEST

OUTPUT = Path("experiment_results/last_reserve.json")


def evidence(d):
    # Don't count favourable spoilage changes as a liquidity gain. Where
    # clearance is unknown, charge the full premium and assign no gain.
    d["value"] = d["qty"]*d["uy"]
    d["relative"] = d["premium"]/d["value"]
    d["extra"] = np.minimum(d["gain1"], d["net1"]+d["premium"])
    d["score"] = np.where(d["ok1"], d["extra"], 0.)-d["premium"]
    for k in ("open", "win", "hours"):
        d[k+"3any"] = d[k+"1"] | d[k+"2"] | d[k+"3"]
    d["win_clean"] = d["win1"] & d["clean1"]
    d["together"] = d["win1"] & d["hours1"]
    d["portable"] = d["win1"] & (d["net1"]-d["gain1"] <= 0)
    d["positive"] = d["gain1"] > 0
    d["now_score"] = d["gain0"]-d["premium"]
    d["costly"] = d["premium"] > 0
    d["critical"] = d["Ky"] > 0
    d["past"] = d["Py"] > 0


def tally(d, m):
    fields = ("costly funded transit own_use missing ok0 open0 win0 ok1 open1 positive win1 "
              "hours1 together portable clean1 win_clean ok2 open2 win2 ok3 open3 win3 "
              "open3any win3any hours3any same_peer exact any_exact critical past warn no_refill "
              "overlap0 overlap hours0 combined combined_win combined_exact")
    out = {k:int(d[k][m].sum()) for k in fields.split()}
    out["n"] = int(m.sum())
    if out["n"]:
        out.update(premium=float(d["premium"][m].sum()), median=float(np.median(d["relative"][m])),
                   credit=float(d["gain1"][m].sum()), score=float(d["score"][m].sum()),
                   now_score=float(d["now_score"][m].sum()),
                   combined_net=float(d["combined_net"][m].sum()),
                   verified_score=float(d["score"][m & d["ok1"]].sum()))
    return out


def describe(d):
    rare, inv, alt, costly = d["y"] < 8, d["inv"], d["replace"], d["costly"]
    sample = inv & alt & costly
    pay = ~inv & alt & costly
    main = dict(consume=~inv & alt, inventory=inv & alt, skip=inv & ~alt,
                skip_no_alt=inv & ~alt & ~d["has_alt"],
                consume_paid=pay, free=inv & alt & ~costly, paid=sample,
                warned=pay & d["warn"], unwarned=pay & ~d["warn"],
                warned_late=pay & d["warn"] & (d["cycle"] >= 419),
                warned_funded=pay & d["warn"] & d["ok0"],
                forgo=~inv & ~alt, forgo_warn=~inv & ~alt & d["warn"],
                forgo_warn_late=~inv & ~alt & d["warn"] & (d["cycle"] >= 419),
                forgo_other=~inv & ~alt & ~d["warn"],
                forgo_no_alt=~inv & ~alt & ~d["has_alt"],
                producer=sample & (d["role"] == 12), retailer=sample & (d["role"] == 11),
                consumer=sample & (d["role"] == 10), no_refill=sample & d["no_refill"],
                no_refill_producer=sample & d["no_refill"] & (d["role"] == 12),
                no_refill_nonprod=sample & d["no_refill"] & (d["role"] != 12),
                funded_consume=pay & d["ok0"],
                tiny=sample & (d["relative"] <= .01), same_partner=sample & d["same_peer"],
                experienced=sample & d["critical"], no_experience=sample & ~d["critical"],
                paid_before=sample & d["past"] & ~d["critical"], exact=sample & d["exact"])
    return {k:{group:tally(d, m & g) for group, g in (("rare",rare), ("other",~rare),
                                                        ("all",True), ("g0",d["y"] == 0))}
            for k, m in main.items()}


def features(d, kind):
    cols = [np.ones(len(d["qty"]))]
    def add(x):
        z = np.log1p(x)
        cols.extend((z, z*z))
    if kind != "memory":
        add(d["premium"])
        add(d["relative"]*100)
        add(d["value"])
    if kind in ("stock", "accept", "payments", "local"):
        add(d["qty"]/np.maximum(d["floor"], 1.e-8))
        add(d["cover"])
        cols.extend([d["role"] == 11, d["role"] == 12, d["same_peer"]])
    if kind in ("accept", "payments", "local", "memory"):
        for k in ("Ay", "Az"):
            add(d[k])
    if kind in ("payments", "local", "memory"):
        for k in ("Py", "Pz", "today"):
            add(d[k])
    if kind in ("local", "memory"):
        for k in ("Ky", "Kz"):
            add(d[k])
    return np.column_stack(cols)


def report(d, p, mask, target, cutoff):
    v, y = p[mask], d[target][mask].astype(float)
    head = np.zeros(len(mask), bool)
    num = max(1, int(mask.sum()//10))
    head[np.flatnonzero(mask)[np.argsort(-v, kind="stable")[:num]]] = True
    return dict(n=len(y), hits=int(y.sum()), pred=float(v.sum()),
                loss=float(-np.log(np.where(y,p[mask],1-p[mask])).mean()),
                brier=float(np.square(v-y).mean()), top_n=num, top_hits=int(d[target][head].sum()),
                select=tally(d, mask & (p >= cutoff)))


def forecast(train, test):
    result = {}
    targets = ("open1", "win1")
    outcomes = np.column_stack([train[k] for k in targets]).astype(float)
    rare = test["y"] < 8
    groups = {"rare": rare, "other": ~rare, "all": np.ones(len(rare), bool),
              "nonprod":test["role"] != 12, "producer":test["role"] == 12}
    for kind in ("price", "memory", "stock", "accept", "payments", "local"):
        x = features(train, kind)
        model = fit(x, outcomes)
        test_p = predict(features(test, kind), model)
        train_p = predict(x, model)
        result[kind] = {}
        for j, k in enumerate(targets):
            cutoff = float(np.quantile(train_p[:, j], .99))
            result[kind][k] = {label:report(test, test_p[:, j], group, k, cutoff)
                               for label, group in groups.items()}
            result[kind][k]["cutoff"] = cutoff
    return result


def summarize():
    arms, frames, paid = {}, [], {}
    for seed in SEEDS:
        path = DEST/f"panel_{seed}.npz"
        with np.load(path) as f:
            d = {k:f[k] for k in f.files if k != "counts"}
            counts = f["counts"].sum(axis=0)
        evidence(d)
        arms[seed] = dict(counts=counts.tolist(), panel=digest(path),
                          trace=json.loads((DEST/f"{seed}_inventory_bid"/"verified.json").read_text()),
                          summary=describe(d))
        frames.append(d)
        paid[seed] = subset(d, d["inv"] & d["replace"] & d["costly"])
    totals = np.sum([a["counts"] for a in arms.values()], axis=0)
    result = dict(arms=arms, counts=totals.tolist(), summary=describe(concat(frames)),
                  rows=["payments", "last", "substitutable"],
                  columns=["consume_other", "consume_rare", "inventory_other", "inventory_rare"],
                  train=[380,414], test=[419,450], forecast={})
    for s, other in zip(SEEDS, SEEDS[::-1]):
        train = subset(paid[other], paid[other]["cycle"] <= 414)
        test = subset(paid[s], paid[s]["cycle"] >= 419)
        result["forecast"][s] = forecast(train, test)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    _worker_setup(8)
    with AwakeGuard():
        summarize()
