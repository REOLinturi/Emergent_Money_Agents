"""Cross-seed check of regular supply relationships against *prior* production and access."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_network_stats import corr, ranks

SEEDS = (2129, 2131)
SIZES = (30, 100)
BOOKS = (("joint", 3), ("joint", 1), ("joint", 5), ("fifo", 3), ("lifo", 3))
SIDES = ("sources", "buyers")
COLUMNS = ("effective", "offers", "contacts", "random")
MODELS = {"mean": (), "need": ("size",), **{k: ("size", k) for k in COLUMNS},
          "selection": ("size", "random", "advantage")}


def verified(path, code):
    if digest(path) != code:
        raise ValueError(f"Changed input: {path}")
    return json.loads(path.read_bytes())


def exposures(rows, state, m):
    if [r["cycle"] for r in rows] != list(range(426, 451)) or state["period"] != 450:
        raise ValueError("Exposures must predate both outcome intervals")
    daily = np.asarray([r["products"]["effective"] for r in rows], float)
    if (daily.shape != (25, m) or not np.isfinite(daily).all()
            or np.min(daily) < 1.-1.e-10 or np.max(daily) > 10_000.00001):
        raise ValueError("Invalid production concentration")
    mean = daily.mean(axis=0)
    makers = sorted((p for p in state["products"] if p["kind"] == "makers"),
                    key=lambda p: p["good"])
    if [p["good"] for p in makers] != list(range(m)):
        raise ValueError("Missing or repeated maker record")
    out = []
    for g, item in enumerate(makers):
        n, seen, base = item["count"], item["mean"], item["expected"]
        if (not isinstance(n, int) or not 0 <= n <= 10_000 or not 0 <= seen <= min(n, 100)
                or not np.isclose(base, n/100, atol=1.e-10, rtol=0.)):
            raise ValueError("Inconsistent accessible producer counts")
        out.append(dict(good=g, effective=float(mean[g]), offers=n, contacts=seen, random=base))
    return out


def observations(prior, products, book, days):
    out = []
    for x, row in zip(prior, products, strict=True):
        counts = row["onward"][book][str(days)]
        record = dict(x)
        for side in SIDES:
            n, left = counts[side], counts[side+"_left"]
            if not isinstance(n, int) or not isinstance(left, int) or not 0 <= left <= n:
                raise ValueError("Inconsistent pair counts")
            record.update({side: n, side+"_left": left, side+"_rate": left/n if n else None})
        out.append(record)
    return out


def design(current, side, baseline=None):
    """Align the g-index before excluding undefined rates. Concentration increases with x."""
    def transformed(row):
        return -np.log1p([row[k] for k in COLUMNS])

    if [r["good"] for r in current] != list(range(len(current))):
        raise ValueError("Misaligned product identifiers")
    if baseline is not None and (len(baseline) > len(current) or
                                 [r["good"] for r in baseline] != list(range(len(baseline)))):
        raise ValueError("Misaligned product pairs")
    n = len(current) if baseline is None else len(baseline)
    keep, points, outcome = [], [], []
    for g in range(n):
        actual = current[g][side+"_rate"]
        first = 0. if baseline is None else baseline[g][side+"_rate"]
        if actual is None or first is None:
            continue
        keep.append(g)
        x = transformed(current[g])
        if baseline is not None:
            x -= transformed(baseline[g])
        points.append(x)
        outcome.append(actual-first)
    data = dict(zip(COLUMNS, np.asarray(points, float).reshape(-1, len(COLUMNS)).T, strict=True))
    data["advantage"] = data["random"]-data["contacts"]
    data["size"] = np.log1p(keep)
    return keep, data, np.asarray(outcome)


def direction(x, y):
    tied_x, tied_y = np.abs(x) <= 1.e-12, np.abs(y) <= 1.e-12
    clear = ~(tied_x | tied_y)
    return dict(n=len(x), same=int((clear & (x*y > 0)).sum()),
                opposite=int((clear & (x*y < 0)).sum()),
                less_available=int((x > 1.e-12).sum()),
                tied=int((~clear).sum()), tied_y=int(tied_y.sum()),
                rho=corr(ranks(x), ranks(y)) if len(y) >= 2 else None)


def predictions(train, target, test):
    """No test outcome enters either the fit or the output range."""
    def matrix(data, features):
        return np.column_stack([np.ones(len(data["size"])), *(data[k] for k in features)])

    out = {"zero": np.zeros(len(test["size"]))}
    for model, features in MODELS.items():
        a = matrix(train, features)
        if len(a) <= a.shape[1]:
            continue
        coef, _, rank, _ = np.linalg.lstsq(a, target, rcond=None)
        if rank == a.shape[1]:
            out[model] = matrix(test, features) @ coef
    return out


def evaluate(train, test):
    goods, data, y = test
    predicted = predictions(train[1], train[2], data)
    scores = {}
    if goods:
        for model, p in predicted.items():
            error = p-y
            mse = float(np.mean(error**2))
            scores[model] = dict(mae=float(np.mean(abs(error))), mse=mse, rmse=mse**.5)
    return dict(n=len(y), training=len(train[2]), goods=goods, scores=scores,
                higher=int((y > 1.e-12).sum()), mean=float(y.mean()) if goods else None,
                association={k: direction(data[k], y) for k in (*COLUMNS, "advantage")})


def compare(data, side):
    panels = {k: {} for k in ("paired", "small", "large")}
    for seed in SEEDS:
        a, b = [data[seed, m] for m in SIZES]
        panels["paired"][seed] = design(b, side, a)
        panels["small"][seed] = design(a, side)
        panels["large"][seed] = design(b, side)
    return {key: {str(test): evaluate(panel[train], panel[test])
                  for train, test in (SEEDS, SEEDS[::-1])}
            for key, panel in panels.items()}


def load_case(root, size, seed, stores, shelf, pool):
    proof = shelf["cases"][str(size)]["proof"][str(seed)]
    src = root/"price_sale_days"/f"{size}_{seed}_stocked-hold.json"
    manifest = verified(src, proof["original"])["inputs"]["manifest"]
    folder = Path(manifest["source"])
    h = verified(folder/"complete.json", manifest["history"])
    cfg = h["manifest"]["config"]
    case = stores["cases"][f"{size}_{seed}"]
    if (h["manifest"]["arm"] != "stocked-hold" or h["cycles"] != 500
            or h["manifest"]["seed"] != seed or cfg["seed"] != seed or cfg["population"] != 10000
            or cfg["goods"] != size or cfg["acquaintances"] != 100 or cfg["active_acquaintances"] != 100
            or h["archives"]["state_450"] != manifest["late_start"]
            or h["archives"]["state_500"] != manifest["end"]
            or case["seed"] != seed or case["goods"] != size or len(case["products"]) != size):
        raise ValueError("Unmatched economies")
    cache = json.loads((root/"price_sourcing"/f"{size}_{seed}.json").read_bytes())
    if cache["inputs"] != stores["inputs"] or cache["result"] != case:
        raise ValueError("Broken sourcing cache")
    snapshot, = [s for s in pool["pairs"]["stocked-hold"][str(seed)][str(size)]["states"]
                 if s["period"] == 450]
    if snapshot["checkpoint"] != manifest["late_start"]["npz"]:
        raise ValueError("Access measured in a different state")
    block = folder/"rows_450.json"
    signature = h["blocks"]["450"][block.name]
    return (exposures(verified(block, signature), snapshot, size), case["products"],
            dict(early=signature, snapshot=snapshot["checkpoint"], history=manifest["history"]))


def run(root):
    records, checks, raw = {}, {}, {}
    idx, access = root/"price_sourcing.json", root/"price_assortment_access_states.json"
    stores, contacts = [json.loads(p.read_bytes()) for p in (idx, access)]
    shelf = verified(root/"price_shelf_memory.json", stores["inputs"]["files"]["price_shelf_memory.json"])
    for scripts in (contacts["sources"], stores["inputs"]["sources"]):
        if any(digest(Path(__file__).with_name(k)) != v for k, v in scripts.items()):
            raise ValueError("Observer changed")
    for seed in SEEDS:
        for m in SIZES:
            a, b, checks[f"{m}_{seed}"] = load_case(root, m, seed, stores, shelf, contacts)
            raw[seed, m] = a, b
    table = []
    for book, days in BOOKS:
        d = {k: observations(*v, book, days) for k, v in raw.items()}
        for (seed, m), values in d.items():
            table.extend(dict(seed=seed, goods=m, book=book, days=days, **r) for r in values)
        records[f"{book}_{days}"] = {side: compare(d, side) for side in SIDES}

    out = root/"price_sourcing_scale.csv"
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    sources = (idx, access, Path(__file__), Path(__file__).with_name("price_network_stats.py"))
    _atomic_write_json(out.with_suffix(".json"),
                       dict(inputs={f.name: digest(f) for f in sources}, histories=checks,
                            table=digest(out), tests=records, models=MODELS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiment_results"))
    run(parser.parse_args().results)
