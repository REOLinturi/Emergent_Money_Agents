"""Forward prediction audit. Scores never enter the simulation."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .analyze_positions import FIRST, LAST, GOODS, SIZE, SEEDS
else:
    from analyze_positions import FIRST, LAST, GOODS, SIZE, SEEDS


TARGETS = ("stranger", "stranger_none", "fresh_none", "none")
FIT = FIRST+15
TEST = FIT+24


def sample(d, rare):
    # Three disjoint time segments. Early outcomes are observed by FIT.
    good = d["key"] % GOODS
    n = d["cycle"]
    base = (good < 8) == rare
    old = base & (n < FIT) & ((n-FIRST) % 3 == 0)
    idx = np.flatnonzero(base & (n >= FIT) & ((n-FIT) % 3 == 0))
    key = d["key"]
    def past(mask):
        return np.bincount(key[old & mask], minlength=SIZE)[key[idx]]
    historical = [past(True), past(d["use"]), past(d["stranger"]), past(d["fresh"])]
    scores = tuple(d[k][idx] for k in TARGETS)
    return idx, historical, np.column_stack(scores).astype(float)


def design(d, idx, history):
    g = d["key"][idx] % GOODS
    count, breadth, pay = (d[k][idx] for k in ("count", "breadth", "paid"))
    role = d["role"][idx]
    margin = d["margin"][idx]
    x = [np.ones(len(g)), role == 11, role == 12, d["flat"][idx], np.isfinite(margin),
         np.nan_to_num(margin).clip(-1, 2), np.log1p(d["contacts"][idx])]
    x.extend(g == k for k in np.unique(g)[1:])
    for v in (count, pay, d["gross"][idx], d["value"][idx], d["cover"][idx]):
        z = np.log1p(v)
        x.extend((z, z*z))
    x.extend([count == 0, count == 1, pay == 0, np.log1p(count)*np.log1p(pay)])
    x.extend(history)
    p = len(x)
    b = np.log1p(breadth)
    x.extend([b, b*b, breadth >= 2, breadth/np.maximum(count, 1)])
    return np.column_stack(x), p


def fit(x, y):
    """Penalized logit, unpenalized intercept. Standardization uses training data only."""
    center, sd = x.mean(axis=0), x.std(axis=0)
    center[0] = 0.
    sd[sd < 1e-8] = 1.
    z = (x-center)/sd
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0.
    coefs, iterations = [], []
    for v in y.T:
        w = np.zeros(x.shape[1])
        w[0] = np.log(v.mean()/(1-v.mean()))
        for step in range(40):
            score = z@w
            prob = 1/(1+np.exp(-np.clip(score, -40, 40)))
            grad = z.T@(prob-v)+penalty@w
            if np.max(np.abs(grad)) < 1e-5:
                break
            h = z.T@(z*(prob*(1-prob))[:, None])+penalty
            delta = np.linalg.solve(h, grad)
            # Damp early steps for very rare outcomes with high-leverage predictors.
            shift = z@delta
            def loss(t):
                a = w[1:]-t*delta[1:]
                s = score-t*shift
                return np.logaddexp(0., s).sum()-v@s + .5*(a@a)
            start = loss(0.)
            t = 1.
            while loss(t) > start-1e-4*t*(grad@delta)+1e-9:
                t *= .5
                if t < 1e-10:
                    raise RuntimeError("No descent")
            w -= t*delta
        else:
            raise RuntimeError("No convergence")
        coefs.append(w)
        iterations.append(step)
    return center, sd, np.column_stack(coefs), iterations


def predict(x, model):
    center, sd, w, _ = model
    return 1/(1+np.exp(-np.clip(((x-center)/sd)@w, -35, 35)))


def assess(y, p):
    top = max(1, len(p)//10)
    hits = y[np.argpartition(-p, top-1)[:top]]
    return dict(n=len(y), hits=int(y.sum()), pred=float(p.mean()),
                logloss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),
                brier=float(np.mean((p-y)**2)), top_n=top, top_hits=int(hits.sum()))


def forecast(d, rare):
    idx, history, y = sample(d, rare)
    days = d["cycle"][idx]
    train = days < TEST
    x, p = design(d, idx, history)
    out = dict(training=int(train.sum()), testing=int((~train).sum()))
    for kind, width in (("base", p), ("breadth", x.shape[1])):
        model = fit(x[train, :width], y[train])
        probs = predict(x[~train, :width], model)
        rows = out[kind] = dict(iterations=model[-1], features=width)
        for k, v, pr in zip(TARGETS, y[~train].T, probs.T, strict=True):
            rows[k] = assess(v, pr)
            rows[k]["by_cycle"] = {int(n): assess(v[days[~train] == n], pr[days[~train] == n])
                                    for n in np.unique(days[~train])}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("positions", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        result = dict(earlier=FIRST, fit=FIT, test=TEST, last=LAST, stride=3, arms={})
        for seed in SEEDS:
            with np.load(args.positions/f"{seed}_inventory_bid"/"holdings.npz") as f:
                data = {k: f[k] for k in ("key", "cycle", "use", "fresh", "count", "breadth", "paid",
                                          "role", "margin", "flat", "contacts", "gross", "value",
                                          "cover", *TARGETS)}
            result["arms"][seed] = {}
            for group in ("rare", "common"):
                r = forecast(data, group == "rare")
                result["arms"][seed][group] = r
                print(seed, group, r["testing"], *(r[k]["stranger_none"]["logloss"]
                                                  for k in ("base", "breadth")), flush=True)
            del data
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
