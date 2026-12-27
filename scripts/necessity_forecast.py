"""Forward comparison of acceptance, own payment counts and lack of substitutes."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_positions import AGENTS, GOODS, SIZE, matched
from scripts.equal_capture import TRACE, SEEDS
from scripts.equal_results import load as load_pairs, diff, scores
from scripts.mature_capture import BEGIN, FIRST, LAST
from scripts.necessity_capture import describe
from scripts.position_forecast import fit, predict
from scripts.run_inventory_pairs import standardization_configs

SOURCE = Path("runs/payment_position_2039_2053")
CHECKS = Path("runs/acceptance_history_2039_2053/checks.json")
TARGETS = ("none", "stranger_none", "tight")
HOLD = ("key", "count", "paid", "breadth", "contacts", "value", "cover", "role", "gross")
TEST = 419
MODELS = ("count", "critical", "count_critical", "count_paid", "count_paid_critical",
          "local", "local_critical")


def experience(trace, seed):
    ref = json.loads((trace/"capture.json").read_bytes())["arms"][str(seed)]
    histories = []
    for day in range(BEGIN, LAST):
        with np.load(trace/f"{seed}_inventory_bid"/f"trade_{day}.npz") as f:
            t, only = f["trades"], f["good_none"]
        log = ref["counts"][str(day)]
        if len(t) != log["trades"] or len(only) != log["payments"]:
            raise ValueError("Incomplete history")
        obs = describe(t, only)
        histories.append(np.stack([np.bincount(obs[k]//AGENTS, minlength=SIZE)
                                   for k in ("sent", "pay")] + [obs["critical"]]))
    # Index i uses only the five observations preceding FIRST+i.
    return np.lib.stride_tricks.sliding_window_view(np.stack(histories), 5, axis=0).sum(axis=-1)


def mature(seed, history, checks):
    path = SOURCE/f"{seed}_inventory_bid"/"holdings.npz"
    if digest(path) != checks[str(seed)]["panel_sha256"]:
        raise ValueError("Unverified opening-position panel")
    with np.load(path) as src:
        cycle = src["cycle"]
        keep = (cycle-FIRST) % 3 == 0
        data = {k:src[k][keep] for k in (*HOLD, *TARGETS, "cycle", "use")}
    extra = CHECKS.parent/f"{seed}.npz"
    if digest(extra) != checks[str(seed)]["history_sha256"]:
        raise ValueError("Unverified previous analysis")
    with np.load(extra) as h:
        for k in ("both_new_none", "novel_none"):
            data[k] = h[k][keep]
    day, key = data["cycle"]-FIRST, data["key"]
    for i, field in enumerate(("count","paid")):
        np.testing.assert_array_equal(history[day,i,key], data[field])
    data["critical"] = history[day,2,key]
    return data


def subset(d, mask):
    return {k:x[mask] for k,x in d.items()}


def concat(parts):
    return {k:np.concatenate([d[k] for d in parts]) for k in parts[0]}


def predictors(d, model):
    # All inputs are local. Group labels are used for reporting only.
    cols = [np.ones(len(d["key"]))]
    def add(k):
        x = np.log1p(d[k].astype(float))
        cols.extend((x, x*x, x == 0))
    if model != "critical":
        add("count")
    if model.startswith(("count_paid","local","wallet")):
        add("paid")
    if model.startswith(("local","wallet")):
        cols.extend([d["role"] == 11, d["role"] == 12])
        for k in ("contacts","breadth","value","cover","gross"):
            add(k)
    if model.startswith("wallet"):
        for k in ("available","total_value","total_paid","total_count"):
            add(k)
        if model.startswith("wallet_pool"):
            add("total_critical")
    if model.endswith("critical"):
        add("critical")
    return np.column_stack(cols)


def best_one(group, score, outcome):
    # One nomination per personal basket, splitting ties rather than using product order.
    labels, ids = np.unique(group, return_inverse=True)
    maximum = np.full(len(labels), -np.inf)
    np.maximum.at(maximum, ids, score)
    take = maximum[ids] == score
    hits = np.bincount(ids[take], weights=outcome[take])
    return len(labels), float((hits/np.bincount(ids[take])).sum())


def evaluate(d, models, targets=TARGETS):
    g = d["key"] % GOODS
    baskets = d["key"]//GOODS + AGENTS*d["cycle"].astype(np.int64)
    result = {}
    for model, reg in models.items():
        scores = predict(predictors(d, model), reg)
        group_results = result[model] = {}
        for label, valid in (("rare", g < 8), ("other", g >= 8), ("all", g >= 0),
                             ("rare_paid", (g < 8) & (d["paid"] > 0))):
            metrics = group_results[label] = {}
            for k, forecast in zip(targets, scores.T, strict=True):
                y, p = d[k][valid], forecast[valid]
                row = metrics[k] = dict(n=len(y), events=int(y.sum()), pred=float(p.sum()),
                    loss=float(-np.log(np.where(y,p,1-p)).sum()), brier=float(np.square(p-y).sum()))
                if k == "none":
                    row["baskets"], row["hits"] = best_one(baskets[valid], p, y)
    return result


def compare(d):
    # Matching on exact number of deliveries and own consumption payments.
    good, n, paid = d["key"] % GOODS, d["count"], d["paid"]
    cover = np.floor(np.log2(np.maximum(1.e-10,d["cover"])))
    price = np.floor(np.log2(np.maximum(1.e-10,d["value"])))
    phase = (d["cycle"]-FIRST)//15
    results = {}
    fields = ["use", *TARGETS, "both_new_none", "novel_none"]
    for label, valid in (("rare", good < 8), ("other", good >= 8)):
        out = results[label] = {}
        cohort = valid & (paid > 0)
        high = d["critical"] > 0
        basis = [good, phase, d["role"], cover, n, paid]
        for name, keys, sel in (
            ("same_counts", basis, cohort),
            ("single_payment", basis, cohort & (paid == 1)),
            ("activity", basis+[price,d["breadth"],d["contacts"]//10], cohort),
            ("within", [d["key"], cover, n, paid], cohort),
            ("within_activity", [d["key"], cover, n, paid, d["role"], price, d["breadth"]], cohort),
            ("own_basket", [d["key"]//GOODS,d["cycle"],d["role"],cover,n,paid], cohort)):
            out[name] = matched(d, np.flatnonzero(sel), keys, high, fields)
        for group, m in (("no_pay", valid & (paid==0)), ("replaceable", cohort & ~high),
                         ("critical",cohort & high)):
            out[group] = dict(n=int(m.sum()), **{k:int(d[k][m].sum()) for k in fields})
    return results


def validate_external(root, name, day):
    path = root/f"{name}_{day}.npz"
    with np.load(path) as f:
        if f["arm"] != name or f["day"] != day:
            raise ValueError("Unexpected arm")
        data = {k:f[k] for k in (*HOLD, "critical", *TARGETS, "use")}
        meta = {k:str(f[k]) for k in ("log","native")}
    data["cycle"] = np.full(len(data["key"]), day)
    return data, dict(meta, sha256=digest(path))


def paired_data(seed, past):
    d = load_pairs(seed)
    n, key = d["cycle"].astype(int)-FIRST, d["key"]
    for i, field in enumerate(("count","paid")):
        np.testing.assert_array_equal(past[n,i,key], d[field])
    d["critical"] = past[n,2,key]
    return d


def pair_predictions(train, test):
    """Choose one of two equal-cost lots. No payoff information in inputs."""
    out = {}
    for target in ("net1","best3","marginal"):
        learn = train["cycle"][:,0] <= 414
        keep = test["cycle"][:,0] >= 419
        if target == "marginal":
            learn &= train["funded"].all(axis=1)
            keep &= test["funded"].all(axis=1)
        def features(d):
            return dict(count=diff(np.log1p(d["count"])), paid=diff(np.log1p(d["paid"])),
                        critical=diff(np.log1p(d["critical"])),
                        local=scores(d, True))
        a,b = features(train),features(test)
        y = np.sign(diff(train[target])[learn])
        preds = {k:b[k] for k in ("count","paid","critical")}
        for label, fields in (("local",["local"]), ("extended",["local","critical"])):
            x = np.column_stack([a[k] for k in fields])[learn]
            scale = np.maximum(1.e-6, x.std(axis=0))
            x /= scale
            weights = np.linalg.solve(x.T@x + np.eye(x.shape[1])*len(x)*.01, x.T@y)
            preds[label] = np.column_stack([b[k] for k in fields])@(weights/scale)
        out[target] = {}
        for label, mask in (("all",keep), ("rare",keep & (test["g"] < 8).all(axis=1)),
                            ("merchant",keep & (test["role"][:,0]==11)),
                            ("different",keep & (b["critical"] != 0))):
            gap = diff(test[target])[mask]
            hits = gap != 0
            row = out[target][label] = dict(n=len(gap),decisive=int(hits.sum()),
                informative=int(np.sum(hits & (b["critical"][mask] != 0))),
                different=int(np.sum(b["critical"][mask] != 0)))
            for name,p in preds.items():
                sign = np.sign(p[mask])
                row[name] = dict(correct=float(((1+np.sign(gap)*sign)*.5)[hits].sum()),
                                 above_random=float((sign*gap).sum()/2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    checks = json.loads(CHECKS.read_bytes())
    report = dict(train=[], test=[], comparisons={}, forward={}, external={}, checks=checks,
                  input_digests={}, horizon=3, window=5, models={})
    _worker_setup(8)
    with AwakeGuard():
        held, training, pairs = {}, [], {}
        for seed in SEEDS:
            z = experience(TRACE, seed)
            pairs[seed] = paired_data(seed, z)
            panel = mature(seed, z, checks)
            report["comparisons"][seed] = compare(panel)
            # Last outcome 415; test outcomes begin 419. No overlapping forecast targets.
            train = panel["cycle"] <= 413
            test = panel["cycle"] >= TEST
            report["train"] = np.unique(panel["cycle"][train]).tolist()
            report["test"] = np.unique(panel["cycle"][test]).tolist()
            held[seed] = subset(panel, test)
            training.append(subset(panel, train))
            del panel
            print("linked",seed,flush=True)
        report["pairs"] = {s:pair_predictions(pairs[t],pairs[s]) for s,t in zip(SEEDS,SEEDS[::-1])}
        del pairs
        d = concat(training)
        del training
        y = np.column_stack([d[k] for k in TARGETS]).astype(float)
        report["n_train"] = len(y)
        models = {}
        for model in MODELS:
            reg = models[model] = fit(predictors(d,model), y)
            report["models"][model] = dict(center=reg[0].tolist(), scale=reg[1].tolist(),
                                           beta=reg[2].tolist(), steps=reg[3])
            print("fit", model, reg[3], flush=True)
        del d, y
        for seed,data in held.items():
            report["forward"][seed] = evaluate(data, models)
            print("test",seed,flush=True)
        for name in standardization_configs():
            for day in (46,156,306,496):
                label = f"{name}_{day}"
                data, check = validate_external(args.external,name,day)
                report["input_digests"][label] = check
                report["external"][label] = evaluate(data, models)
        args.out.write_text(json.dumps(report,indent=1,allow_nan=False))


if __name__ == "__main__":
    main()
