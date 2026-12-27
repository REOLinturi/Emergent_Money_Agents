"""Separate product mix from routing in exactly the same 100-good economies.

Never run a model here. All three policies use identical frozen A/V weights.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_access import stages, with_origins
from scripts.price_assortment_delivery import POLICIES as BOOKS, SEEDS, evaluate, history
from scripts.price_assortment_depth import earlier_producers, pack, read_row
from scripts.price_assortment_links import process
from scripts.price_assortment_roles import flows, later_rank
from scripts.price_assortment_summary import categories
from scripts.price_chain_indices import weight_sets
from scripts.price_collection_prediction import ROLES
from scripts.price_parcel_audit import balances
from scripts.price_pause_comparison import ARMS, COMPARISONS

RULE = dict(zip("APV", ARMS, strict=True))
MODES = ("units", "common_cost", "common_basket", "equal")
ROUTES = ("any_intermediary", "not_linked", "three_plus", "farm_hub",
          "collector_wholesale", "collector_wholesale_batch", "collector_trade_joint",
          "full", "any_payment", "relay_payment", "mixed_split", "top_share")
USES = ("at_least_2", "at_least_3", "mediated_of_all", "not_linked_of_all",
        "own", "unknown", "unresolved", "returned")
METHODS = ("price_assortment_access.py", "price_assortment_delivery.py",
           "price_assortment_depth.py", "price_assortment_links.py",
           "price_assortment_roles.py", "price_assortment_summary.py",
           "price_chain_indices.py", "price_collection_prediction.py",
           "price_parcel_audit.py", "price_pause_comparison.py")


def gate(study):
    """Check both directions of the predeclared same-sign, two-seed rule."""
    evidence = {}
    for i, j in COMPARISONS[:2]:
        for key in ("living_standard_median", "living_standard_gini"):
            relative = key.endswith("_median")
            threshold = .1 if relative else .05
            changes = []
            for seed in SEEDS:
                cells = study["results"][str(seed)]["cases"]
                x, y = [cells[k]["stats"]["summary"]["401-500"][key] for k in (i, j)]
                if (not np.isfinite([x, y]).all() or min(x, y) < 0
                        or (relative and not x) or (not relative and max(x, y) > 1)):
                    raise ValueError("Invalid macro control")
                changes.append((y - x) / x if relative else y - x)
            evidence[f"{i}{j}_{key}"] = dict(
                changes=changes, threshold=threshold, relative=relative,
                check=min(changes) >= threshold or max(changes) <= -threshold)
    return evidence


def decompose(x, y, old, new):
    """Symmetric within/composition split. Weights can be unnormalised."""
    x, y, u, v = (np.asarray(z, dtype=float) for z in (x, y, old, new))
    if (not len(x) or x.ndim != 1 or any(z.shape != x.shape for z in (y, u, v))
            or not np.isfinite([x, y, u, v]).all() or min(u.min(), v.min()) <= 0
            or min(x.min(), y.min()) < -1.e-9 or max(x.max(), y.max()) > 1. + 1.e-9):
        raise ValueError("Need the same supported products, with positive weights")
    u, v = u / u.sum(), v / v.sum()
    before, after = float(x @ u), float(y @ v)
    within = (y - x) * ((u + v) / 2)
    composition = (v - u) * ((x + y) / 2)
    np.testing.assert_allclose(within + composition, y * v - x * u, atol=1e-14, rtol=0.)
    np.testing.assert_allclose(within.sum() + composition.sum(), after - before, atol=1e-12, rtol=0.)
    return dict(before=before, after=after, change=after - before, within=float(within.sum()),
                mix=float(composition.sum()), n=len(x), up=int(((y-x)>1.e-10).sum()),
                down=int(((x-y)>1.e-10).sum()), median_delta=float(np.median(y - x)))


def components(left, right, shared):
    goods = len(shared)
    if any([v["good"] for v in table["goods"]] != list(range(goods)) for table in (left, right)):
        raise ValueError("Misaligned catalogue")
    base = np.arange(1, goods + 1, dtype=float)**2
    for kind, fields in (("traced", ROUTES), ("total", USES)):
        weights = [weight_sets([r[kind] for r in d["goods"]], shared, shared, base)
                   for d in (left, right)]
        for field in fields:
            x, y = [np.array([r[field] for r in d["goods"]]) for d in (left, right)]
            for group, cols in categories(goods).items():
                for mode in MODES:
                    summary = decompose(x[cols], y[cols], *(w[mode][cols] for w in weights))
                    np.testing.assert_allclose([summary["before"], summary["after"]],
                                               [d["groups"][group][mode][field] for d in (left, right)],
                                               rtol=0, atol=1.e-10)
                    yield dict(denominator=kind, field=field, group=group, weight=mode, **summary)


def supplement(raw, folder, *, eligibility=None):
    n, m, active = raw["inputs"]["dimensions"]
    if n != 10000 or active != 100 or m not in (30, 100) or len(raw["joint"]) != m:
        raise ValueError("Wrong catchment or catalogue for the route observer")
    events, links = process(raw, n, folder)
    proof = balances(raw, m)
    output = dict(links=links, transfers=events, balances=proof, books={})
    early = earlier_producers(folder, m)
    for book in BOOKS:
        channels = raw["channels"][book]
        local = with_origins(channels, n, active)
        who = list(flows(channels, m, None))
        jobs = list(later_rank(raw["routes"][book]["career"]))
        depth = {k:[read_row(g, p["repeat"], k, early[g]) for g,p in enumerate(channels)]
                 for k in ROLES}
        if eligibility is not None:
            eligibility[book] = depth
        groups = {}
        for label, indices in categories(m).items():
            contacts = {k:float(np.mean([local[g][k] for g in indices]))
                        for k in local[0] if k != "good"}
            rows = [channels[g] for g in indices]
            by_weight = {}
            for mode in ("units", "equal"):
                equal = mode == "equal"
                tasks = {k:pack([d[g] for g in indices], equal) for k,d in depth.items()}
                roles = {r["position"]:r for r in who if r["weight"] == mode and r["group"] == label}
                by_weight[mode] = dict(depth=tasks, roles=roles, tce=stages(rows, equal))
            groups[label] = dict(contacts=contacts, **by_weight)
        output["books"][book] = dict(careers=jobs, groups=groups)
    return output


def paired(study, root, seed, original, files, keys="APV"):
    docs = study["results"][str(seed)]["cases"]
    sources = {}
    table = {}
    for key in keys:
        case = docs[key]
        arm = RULE[key]
        folder = Path(case["source"])
        stats = case["stats"]
        context = dict(native=study["native"], pairs={arm:{str(seed):{"100":stats}}})
        if (folder.name != f"{seed}_{arm}" or digest(folder/"trial.json") != stats["settings"]
                or case["people"]["history"] != stats["meta"]):
            raise ValueError("Unmatched case")
        raw, prices, proof = history(context, folder, root/"price_assortment_routes", root, seed, arm, 100)
        files.update(proof)
        late = raw["supplier_meta"]
        if (late["start"] != 450 or late["cycles"] != 50
                or any(late[k] != case["turns"][k] for k in ("decisions","trades"))):
            raise ValueError("Budget audit does not match the delivery trace")
        sources[key] = raw, prices
    # The same two control arms determine prices whether or not P is included.
    shared = np.sqrt(sources["A"][1] * sources["V"][1])
    for key, (raw, prices) in sources.items():
        result = evaluate(raw, prices, shared, 100)
        if key != "P" and original[RULE[key]][str(seed)]["100"] != result:
            raise ValueError("Failed to reproduce a 100-good control")
        result["supplement"] = supplement(raw, Path(docs[key]["source"]))
        table[key] = result
    return table, shared


def study_routes(root, meta, files, keys="APV"):
    src = root/"price_assortment_delivery.json"
    files[src.as_posix()] = digest(src)
    original = json.loads(src.read_bytes())
    if (any(digest(Path(p))!=v for p,v in original["inputs"].items()) or
            any(digest(Path(__file__).with_name(k))!=v for doc in (meta,original)
                for k,v in doc["methods"].items())):
        raise ValueError("Different methods or delivery input")
    cases, contrasts = {}, []
    for seed in SEEDS:
        case, shared = paired(meta, root, seed, original["results"], files, keys)
        for i,j in COMPARISONS:
            if i not in keys or j not in keys:
                continue
            for book in BOOKS:
                rows = components(case[i]["books"][book], case[j]["books"][book], shared)
                contrasts.extend(dict(seed=seed, change_of_rule=i+j, book=book, **row) for row in rows)
        cases[str(seed)] = dict(cases=case, common_price=shared.tolist())
        print(seed, keys, "checked", flush=True)
    scripts = {k:digest(Path(__file__).with_name(k)) for k in (*METHODS, Path(__file__).name)}
    return dict(inputs=files, methods=scripts, arms=keys, results=cases, contrasts=contrasts)


def read_study(root):
    path = root/"price_pause_comparison.json"
    study = json.loads(path.read_bytes())
    if set(study["results"]) != {str(s) for s in SEEDS}:
        raise ValueError("Need both registered seeds")
    files = {path.as_posix():digest(path)}
    for name,value in study["initial"].items():
        src = root/name
        if digest(src) != value:
            raise ValueError("Changed source evidence")
        files[src.as_posix()] = value
    return study, files


def controls(root):
    paths = [root/f"price_assortment_{k}.json" for k in ("summary","households")]
    meta, h = [json.loads(p.read_bytes()) for p in paths]
    files = {p.as_posix():digest(p) for p in paths}
    results = {}
    for s in SEEDS:
        cases = {}
        for label in "AV":
            arm = RULE[label]
            stats = meta["pairs"][arm][str(s)]["100"]
            p = root/"price_assortment_focus"/f"100_{s}_{arm}.json"
            d = json.loads(p.read_bytes())
            if d["inputs"]["history"] != stats["meta"] or d["inputs"]["native"] != meta["native"]:
                raise ValueError("Wrong comparator")
            files[p.as_posix()] = digest(p)
            cases[label] = dict(stats=stats, people=h["pairs"][arm][str(s)]["100"],
                                source=stats["source"], turns=d["observed"])
        results[str(s)] = dict(cases=cases)
    return dict(results=results, native=meta["native"], methods=meta["methods"]), files


def run(root, out, rehearsal=False):
    data, files = controls(root) if rehearsal else read_study(root)
    tests = {} if rehearsal else gate(data)
    if not rehearsal and not any(r["check"] for r in tests.values()):
        raise ValueError("Predeclared check not met; skip physical replay")
    result = study_routes(root, data, files, "AV" if rehearsal else "APV")
    target = out.with_suffix(".csv")
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result["contrasts"][0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result["contrasts"])
    _atomic_write_json(out.with_suffix(".json"), dict(**result, gate=tests, table=digest(target)))
    print(len(result["contrasts"]), "contrasts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("experiment_results"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--controls-only", action="store_true")
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.results, args.out, args.controls_only)
