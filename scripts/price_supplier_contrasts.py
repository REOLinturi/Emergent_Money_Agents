"""Cross-book and cross-seed paired contrasts of suppliers of the SAME good."""
import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_distribution_report import GROUPS
from scripts.price_supplier_routes import CLASSES, CODES, RULES

BOOKS = ("fifo", "lifo")
COHORTS = (*CLASSES, "all")
SIZES = (3000, 10000)
PAIRS = ("small", "large")
METRICS = (
    "active_rate", "delivered_rate", "among_active", "direct_clients",
    "only_direct", "only_relays", "both_routes", "traced_share", "own_share",
    "direct_share", "one_share", "onward_share", "assembly_share", "pooled_share",
    "farm_hub_share", "collector_wholesale_share", "no_pay_traced_share",
    "no_pay_farm_hub_share", "no_pay_collector_wholesale_share",
)


def load_panel(file):
    panel = {}
    with file.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            good = record["group"]
            if good not in GROUPS:
                raise ValueError(f"Unknown group {good}")
            if not good.startswith("g"):
                continue
            key = (int(record["population"]), record["policy"], int(record["seed"]),
                   record["order"], int(good[1:]), record["cohort"])
            if key in panel:
                raise ValueError(f"Duplicate row {key}")
            values = {k:float(record[k]) if record[k] else None for k in METRICS}
            if not all(v is None or 0 <= v <= 1.+1.e-6 for v in values.values()):
                raise ValueError(f"Invalid rates at {key}")
            for name in ("people","previous","production","active","outside","traced"):
                values[name] = float(record[name])
                if not np.isfinite(values[name]) or values[name] < 0:
                    raise ValueError(f"Invalid amount at {key}")
            panel[key] = values
    expected = set(product(SIZES, RULES, CODES, BOOKS, range(30), COHORTS))
    if panel.keys() != expected:
        raise ValueError("Both scales, policies, seeds and books are required")
    for n, rule, seed, good in product(SIZES, RULES, CODES, range(30)):
        rows = {b:{c:panel[n,rule,seed,b,good,c] for c in COHORTS} for b in BOOKS}
        for book in BOOKS:
            cohort = rows[book]
            if abs(cohort["all"]["people"]-n) > 1.e-7:
                raise ValueError("Wrong population")
            for name in ("people","previous","production","active","outside","traced"):
                np.testing.assert_allclose(cohort["all"][name],
                                           sum(cohort[c][name] for c in CLASSES),
                                           rtol=2.e-9, atol=1.e-6)
            for c in COHORTS:
                for name in ("people","previous","production","active"):
                    if cohort[c][name] != rows[BOOKS[0]][c][name]:
                        raise ValueError("Stock interpretation changed output or cohort")
    return panel


def paired(block):
    """Use a common product set across both cohorts, both orders and both seeds."""
    values = np.asarray(block, dtype=float)
    if values.ndim != 4 or values.shape[1:] != (len(CODES), len(BOOKS), len(PAIRS)):
        raise ValueError("Expected good by seed by book by cohort")
    usable = np.isfinite(values).all(axis=(1,2,3))
    rows = values[usable]
    out = dict(count=int(usable.sum()), total=len(values))
    if not len(rows):
        return out
    diff = rows[...,0] - rows[...,1]
    tol = 1.e-10
    mean = rows.mean(axis=(0,1,2))
    by_book = diff.mean(axis=0)
    out.update(small=float(mean[0]), large=float(mean[1]),
               small_minus_large=float(diff.mean()),
               min_delta=float(by_book.min()), max_delta=float(by_book.max()),
               higher=int((diff > tol).all(axis=(1,2)).sum()),
               lower=int((diff < -tol).all(axis=(1,2)).sum()),
               tied=int((np.abs(diff) <= tol).all(axis=(1,2)).sum()),
               deltas={str(s):dict(zip(BOOKS, pair.tolist())) for s,pair in zip(CODES,by_book)})
    return out


def contrasts(panel):
    for n, rule in product(SIZES, RULES):
        for group,(lo,hi) in GROUPS.items():
            if group.startswith("g"):
                continue
            for key in METRICS:
                block = [[[[panel[n,rule,s,b,g,c][key] for c in PAIRS]
                           for b in BOOKS] for s in CODES] for g in range(lo,hi)]
                result = paired(block)
                result["goods"] = [g for g,v in enumerate(block,lo)
                                   if np.isfinite(np.asarray(v,dtype=float)).all()]
                yield dict(population=n,policy=rule,group=group,field=key,**result)


def separate(rates, masses):
    """Split a small-minus-large contrast at common weights (symmetric index)."""
    x = np.asarray(rates, dtype=float)
    w = np.asarray(masses, dtype=float)
    if x.shape != w.shape or x.ndim != 2 or x.shape[1] != 2 or not x.size:
        raise ValueError("Expected matched products and two cohorts")
    if not np.isfinite(w).all() or np.any(w <= 0.) or not np.isfinite(x).all():
        raise ValueError("Decompose only jointly observed products")
    w = w / w.sum(axis=0)
    small, large = (w*x).sum(axis=0)
    within = w.mean(axis=1)*(x[:,0]-x[:,1])
    mix = x.mean(axis=1)*(w[:,0]-w[:,1])
    np.testing.assert_allclose(within+mix, w[:,0]*x[:,0]-w[:,1]*x[:,1], atol=1.e-12)
    return dict(small=small, large=large, change=small-large,
                within=within.sum(), mix=mix.sum(),
                within_by_good=within.tolist(), mix_by_good=mix.tolist())


def components(panel, rows):
    denominators = dict(active_rate="people", delivered_rate="people",
                        among_active="active", direct_clients="outside",
                        only_direct="outside", only_relays="outside", both_routes="outside",
                        own_share="production", traced_share="production")
    for row in rows:
        if not row["count"]:
            continue
        n, rule, key = row["population"], row["policy"], row["field"]
        mass = denominators.get(key, "traced")
        parts = []
        for seed, book in product(CODES, BOOKS):
            data = [[panel[n,rule,seed,book,g,c] for c in PAIRS] for g in row["goods"]]
            rates = [[x[key] for x in pair] for pair in data]
            weights = [[x[mass] for x in pair] for pair in data]
            parts.append(dict(seed=seed, book=book, **separate(rates, weights)))
        mean = {k:float(np.mean([x[k] for x in parts]))
                for k in ("small","large","change","within","mix")}
        yield dict(population=n,policy=rule,field=key,group=row["group"],unit=mass,
                   goods=row["goods"],total=row["total"],average=mean,parts=parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    panel = load_panel(args.source)
    result = list(contrasts(panel))
    _atomic_write_json(args.out,dict(pairs=result, components=list(components(panel,result)),
                                     method=digest(Path(__file__)),
                                     source=digest(args.source), file=args.source.as_posix()))
    print(len(result), "paired supplier contrasts", digest(args.out))


if __name__ == "__main__":
    main()
