"""Does earlier producer fragmentation predict a distinct assembly step?

Offline only. The outcome refers to goods both made and consumed in the later
half-window. One holdout row is one prediction for one product, not a new trial.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_chain_scale import BOOKS, SEEDS, SIZES, RULES
from scripts.price_network_stats import corr, ranks

PERIODS = ((61, 80), (171, 190), (321, 340), (451, 500))
LATE = tuple((e-19, e) for e in range(1000, 3001, 500))
ROLES = ("farm_hub", "collector_wholesale")
OUTCOMES = ("late_share", "matched_share")
MODELS = ("none", "persistence", "base", "previous", "producers")


def product_cells(detail):
    data = {}
    for r in detail:
        if not r["group"].startswith("g") or r["policy"] not in RULES:
            continue
        key = tuple(r[k] for k in ("population", "policy", "order", "sample", "end", "seed"))
        group = data.setdefault(key, {})
        i = int(r["group"][1:])
        if not 0 <= i < 30 or i in group:
            raise ValueError(f"Bad or duplicate good {key}/{i}")
        group[i] = r
    return data


def panel(data, key, field):
    group = data.get(key, {})
    if len(group) != 30:
        raise ValueError(f"Need all 30 goods at {key}")
    effective = np.asarray([group[i]["effective"] for i in range(30)], float)
    y = np.asarray([group[i][field] for i in range(30)], float)
    if (not np.isfinite([effective,y]).all() or np.any(effective <= 0.) or
            np.any(effective > key[0]+1.e-6) or np.any(y < 0.) or np.any(y > 1.+1.e-10)):
        raise ValueError(f"Invalid producer count or unavailable proportion at {key}")
    return effective,y


def pair(data, header, seed, periods, field):
    early, late = periods
    if early[1] >= late[0]:
        raise ValueError("Overlapping samples")
    n, prior = panel(data, (*header, *early, seed), field)
    _, actual = panel(data, (*header, *late, seed), field)
    return n, prior, actual


def association(x, y):
    return corr(ranks(x), ranks(y))


def signed_contrast(left, right):
    x = np.log(right[0]) - np.log(left[0])
    y = right[2] - left[2]
    tied_x, tied_y = np.abs(x) <= 1.e-12, np.abs(y) <= 1.e-12
    both = ~(tied_x | tied_y)
    return dict(same=int(np.sum(both & (x*y > 0.))),
                opposite=int(np.sum(both & (x*y < 0.))),
                tied=int(np.sum(~both)), outcome_ties=int(tied_y.sum()),
                rho_delta=association(x,y), mean_delta=float(y.mean()))


def features(earlier):
    effective, prior = earlier
    return np.column_stack((np.ones(len(prior)), np.log(np.arange(len(prior))+1),
                            prior, np.log(effective)))


def predict(train, earlier):
    """The test outcome is intentionally not an argument."""
    x = features(train[:2])
    z = features(earlier)
    p = dict(none=np.zeros(len(z)), persistence=earlier[1])
    rank = {}
    for j, model in enumerate(MODELS[2:], start=2):
        beta, _, r, _ = np.linalg.lstsq(x[:,:j], train[2], rcond=None)
        p[model] = np.clip(z[:,:j] @ beta, 0., 1.)
        rank[model] = int(r)
    return p, rank


def losses(p, actual):
    score = {}
    for model in MODELS:
        diff = p[model]-actual
        score[model] = dict(mae=float(np.mean(np.abs(diff))), mse=float(np.mean(diff**2)),
                            bias=float(np.mean(diff)))
    diff = np.abs(p["previous"]-actual)-np.abs(p["producers"]-actual)
    score.update(better=int((diff>1.e-12).sum()), worse=int((diff < -1.e-12).sum()),
                 same=int((np.abs(diff)<=1.e-12).sum()))
    return score


def evidence(data, header, periods, seeds, role, outcome):
    n, arm, order = header
    first, last = periods
    field = f"repeat_strict_{role}_{outcome}"
    series = {s: pair(data, header, s, periods, field) for s in seeds}
    base = dict(population=n,policy=arm,order=order,prior_end=first[1],
                sample=last[0],end=last[1],role=role,outcome=outcome)
    comparisons, forecasts, errors = [], [], []
    for seed, (eff, prior, actual) in series.items():
        comparisons.append(dict(**base, seed=seed, rho=association(eff,actual),
                                rho_prior=association(prior,actual),
                                rho_id=association(np.arange(len(actual)),actual),
                                nonzero=int((actual>0.).sum()), mean=float(actual.mean())))
        if len(series) == 1:
            continue
        donor, = series.keys()-{seed}
        p, rank = predict(series[donor], (eff,prior))
        errors.append(dict(**base,train=donor,test=seed,rank=rank,**losses(p,actual)))
        for i in range(len(actual)):
            forecasts.append(dict(**base,train=donor,test=seed,good=i,eff=eff[i],
                                  earlier=prior[i], actual=actual[i],
                                  **{"pred_"+k:v[i] for k,v in p.items()}))
    contrast = [dict(**base,**signed_contrast(*series.values()))] if len(series)==2 else []
    return (comparisons, contrast, errors, forecasts)


def assess(detail):
    data = product_cells(detail)
    results = {k: [] for k in ("association", "differences", "losses", "forecasts")}
    for n in SIZES:
        for arm in RULES:
            for book in BOOKS:
                header = (n,arm,book)
                tests = [(a,b,SEEDS) for a,b in zip(PERIODS, PERIODS[1:])]
                if n == 3000:
                    tests.extend((a,b,SEEDS[:1]) for a,b in zip(LATE, LATE[1:]))
                for first, last, seeds in tests:
                    for role in ROLES:
                        for outcome in OUTCOMES:
                            rows = evidence(data,header,(first,last),seeds,role,outcome)
                            for seq, items in zip(results.values(),rows,strict=True):
                                seq.extend(items)
    return results


def main(source, out):
    info = json.loads(source.read_bytes())
    summary = assess(info["detail"])
    sheet = summary.pop("forecasts")
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sheet[0].keys())
        writer.writeheader()
        writer.writerows(sheet)
    _atomic_write_json(out.with_suffix(".json"),dict(
        source=digest(source), script=digest(Path(__file__)), forecasts=digest(csv_path),
        rows=len(sheet), seeds=SEEDS, **summary))
    print(len(sheet),"product predictions including both stock conventions")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    main(args.source,args.out)
