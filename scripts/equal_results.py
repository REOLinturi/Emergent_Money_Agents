"""Cross-economy, forward tests and descriptive totals for equal-cost choices."""
import json
from pathlib import Path

import numpy as np

from scripts.equal_capture import OUT, SEEDS


def diff(r):
    return r[:, 0]-r[:, 1]


def scores(d, extended):
    # All columns are paired differences of own observations at the decision.
    columns = [np.log(d["rate"]*d["pay_ask"]/d["ask"]), np.log(d["cover"]),
               np.log1p(d["pressure"]), np.log1p(d["multiple"]), np.log1p(d["sales"]/d["need"]),
               np.log1p(d["production"]/d["need"]), np.log(d["bid"]/d["ask"]),
               np.log1p(d["score"])]
    if extended:
        columns.extend([np.log1p(d[k]) for k in ("days", "kinds", "breadth", "count", "paid")])
        columns.extend([d["retention"], np.log1p(d["past_time"]/d["rate"])])
    return np.column_stack([diff(v) for v in columns])


def policies(train, test, metric):
    yield "chosen", diff(test["chosen"].astype(float))
    yield "broad", np.ones(len(test["qty"]))
    yield "low_cover", -diff(test["cover"])
    yield "low_pressure", -diff(test["pressure"])
    yield "past_time", diff(test["past_time"]/test["rate"])
    yield "past_margin", diff(test["margin"])
    yield "past_payments", diff(test["paid"])
    # Symmetric, no intercept. Fit direction rather than time magnitude so
    # a handful of large transactions cannot dominate the model.
    fit = train["cycle"][:, 0] <= 414
    y = np.sign(diff(train[metric])[fit])
    for extended in (False, True):
        X = scores(train, extended)[fit]
        scale = np.maximum(1.e-6, X.std(axis=0))
        X /= scale
        weights = np.linalg.solve(X.T@X+np.eye(X.shape[1])*len(X)*.01, X.T@y)
        yield ("local" if extended else "stock_price"), scores(test, extended)@ (weights/scale)


def stats(v):
    return dict(total=v.sum(axis=0).tolist(), nonzero=(v != 0).sum(axis=0).tolist(),
                broad_wins=int((diff(v) > 0).sum()), narrow_wins=int((diff(v) < 0).sum()))


def evaluate(d, sel, prediction):
    out = dict(n=int(sel.sum()), chosen_broad=int(d["chosen"][sel, 0].sum()),
               actors=int(len(np.unique(d["actor"][sel, 0]))),
               pivotal=d["pivotal"][sel].sum(axis=0).tolist(),
               cost=float(d["cost"][sel, 0].sum()))
    if not sel.any():
        return out
    out["medians"] = {k: np.median(d[k][sel], axis=0).tolist()
                      for k in ("cover", "pressure", "count", "breadth", "kinds", "multiple")}
    if d["funded"][sel].all():
        out["cover_bands"] = bands = {}
        for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, np.inf)]:
            mask = sel[:, None] & (d["cover"] > lo) & (d["cover"] <= hi)
            bands[str(lo)] = dict(lots=int(mask.sum()), gain=int((d["gain"][mask] > 0).sum()),
                                  net=float(d["marginal"][mask].sum()))
    for k in ("net1", "best3", "no_credit", "half_credit", "private_net", "residual", "benefit1",
              "replace1", "carry1", "carry3", "marginal", "marginal_strict", "gain", "strict",
              "gain_post", "strict_post", "loss", "count", "breadth", "days"):
        if k.startswith(("gain", "strict", "marginal", "loss")) and not d["funded"][sel].all():
            continue
        if k.endswith("_post") and not d["post_ok"][sel].all():
            continue
        out[k] = stats(d[k][sel])
    test = sel & (d["cycle"][:, 0] >= 419)
    out["test_n"] = int(test.sum())
    if not test.any():
        return out
    for metric, preds in prediction.items():
        if metric in ("marginal", "gain") and not d["funded"][sel].all():
            continue
        v = d[metric][test]
        actual = np.sign(diff(v))
        test_cycle = d["cycle"][test, 0]
        baseline = (d["chosen"][test]*v).sum(axis=1)
        active = actual != 0
        out["test_"+metric] = result = dict(decisive=int(active.sum()), oracle=float(v.max(axis=1).sum()),
                                            mean_policy=float(v.mean(axis=1).sum()))
        for k, pred in preds.items():
            sign = np.sign(pred[test])
            change = v.mean(axis=1)+sign*diff(v)/2-baseline
            by_block = np.bincount((test_cycle-419)//8, weights=change, minlength=4)
            result[k] = dict(correct=float(((1+actual*sign)*.5)[active].sum()),
                             time=float((change+baseline).sum()), delta=by_block.tolist())
    return out


def subsets(d):
    retail = d["role"][:, 0] == 11
    rare = (d["g"] < 8).all(axis=1)
    multiple = (d["breadth"] >= 2).all(axis=1)
    busy = multiple & (d["count"] >= 10).all(axis=1)
    first = np.zeros(len(retail), bool)
    first[np.unique(d["cycle"][:, 0]*3000+d["actor"][:, 0], return_index=True)[1]] = True
    valid = d["valid"].all(axis=1)
    funds = d["funded"].all(axis=1)
    def bin_of(k):
        return np.floor(np.log2(np.maximum(1, d[k])))
    matched = (diff(bin_of("breadth")) == 0) & (diff(bin_of("count")) == 0)
    return dict(all=retail | ~retail, retail=retail, retail_multiple=retail & multiple,
                retail_first=retail & first, retail_busy=retail & busy,
                retail_busy_matched=retail & busy & matched, retail_rare=retail & rare,
                retail_common=retail & (d["g"] >= 8).all(axis=1), rare=rare,
                retail_narrow_max2=retail & (d["kinds"][:, 1] <= 2),
                valid=valid, retail_valid=retail & valid, clean=valid & d["clean"].all(axis=1),
                funded=funds, retail_funded=retail & funds, rare_funded=rare & funds,
                retail_rare_funded=rare & retail & funds, retail_post=retail & d["post_ok"].all(axis=1),
                post=d["post_ok"].all(axis=1))


def load(seed):
    with np.load(OUT/f"pairs_{seed}.npz") as f:
        d = dict(f)
    d["net1"] = d["benefit1"]-d["carry1"]*d["cost"]
    d["residual"] = d["residual1"]-d["carry1"]*d["cost"]
    d["no_credit"] = d["replace1"]-d["cost"]
    d["half_credit"] = d["half1"]-.5*(1+d["carry1"])*d["cost"]
    d["private_net"] = d["private1"]-d["carry1"]*d["qty"]*d["rate"]*d["pay_ask"]
    d["marginal"] = d["gain"]-d["cost"]*d["loss"]
    d["marginal_strict"] = d["strict"]-d["cost"]*d["loss"]
    return d


if __name__ == "__main__":
    data = {s: load(s) for s in SEEDS}
    results = dict(units="Sums in [broad,narrow] order; predictions tested cycles 419-450; "
                   "delta vs chosen in four 8-cycle blocks; training <=414 on other seed.", arms={})
    for s, other in zip(SEEDS, SEEDS[::-1]):
        d = data[s]
        preds = {k: dict(policies(data[other], d, k)) for k in ("net1", "best3")}
        train = data[other]
        funded = train["funded"].all(axis=1)
        for metric in ("marginal", "gain"):
            preds[metric] = dict(policies({k: v[funded] for k, v in train.items() if v.ndim}, d, metric))
        result = {k: evaluate(d, v, preds) for k, v in subsets(d).items()}
        result["decisions"] = int(d["decisions"])
        result["first_checked"] = int(d["checked"])
        for k in ("capture", "before"):
            record = json.loads((OUT/f"{k}_{s}.json").read_text())
            result[k] = dict(native=record["sha256"],
                             trades_and_quotes=np.sum(list(record["trades_and_quotes"].values()), axis=0).tolist())
        results["arms"][s] = result
    Path("experiment_results/equal_cost.json").write_text(json.dumps(results, indent=1, allow_nan=False))
