"""Reprice the two catalogue samples with identical forward-only lot evidence.

Keep the original controls intact. Recalculate both catalogues; only the 30-good
routing and participant assignments can change. Do not start a simulation.
"""
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_assortment_delivery import POLICIES as BOOKS, RULES, SEEDS, evaluate, history
from scripts.price_assortment_depth import fit, split_row
from scripts.price_assortment_recheck import comparison, source_check
from scripts.price_assortment_summary import categories, ratio
from scripts.price_assortment_view import summary
from scripts.price_collection_prediction import ROLES
from scripts.price_pause_routes import METHODS, supplement


def check_trace(rec, stats, native, m):
    cert, route = rec["inputs"], rec["routes"]
    if (cert["source"] != stats["source"] or cert["history"] != stats["meta"]
            or cert["dimensions"] != [10_000, m, 100] or cert["native"] != native
            or route["end_state"] != "matched" or route["matched_cycles"] != 200
            or (m == 30 and cert.get("replay") != "forward-v1")):
        raise ValueError("Wrong trajectory, catalogue or attribution method")


def corroborate(rec, prior, after, before, expected):
    if (rec["routes"]["output"] != prior["routes"]["output"]
            or any(after[k] != before[k] for k in ("settled", "proposed", "trace"))):
        raise ValueError("Production or decision history changed")
    if expected is None:
        if after != before:
            raise ValueError("The chronological 100-good control changed")
    else:
        changes = comparison(prior, rec, before, after)
        if json.loads(json.dumps(changes, allow_nan=False)) != expected:
            raise ValueError("Does not reproduce the independent lot audit")


def append_panels(extras, rows, seed, arm, m):
    for book, data in extras["books"].items():
        head = dict(seed=seed, arm=arm, goods=m, book=book)
        rows["careers"].extend(dict(**head, **r) for r in data["careers"])
        for group, info in data["groups"].items():
            c = info["contacts"]
            prior = c["opportunity"]
            available = c["forward_available"]
            for mode in ("units", "equal"):
                item = dict(**head, group=group, weight=mode)
                rec = info[mode]
                rows["delivery"].append(dict(
                    **item, **c, **rec["tce"], forward_given=ratio(available, prior),
                    forward_outside=ratio(c["forward_three"] - available, 1. - prior)))
                for role, d in rec["depth"].items():
                    rows["panels"].append(dict(**item, role=role, **d))
                for r in rec["roles"].values():
                    rows["groups"].append(dict(**head, **r))


def comparisons(observations, panels):
    forecasts, contrasts, splits = [], [], []
    positions = {(p["goods"], p["arm"], p["book"], p["role"], p["seed"],
                  p["group"], p["weight"]): p for p in panels}
    if len(positions) != len(panels):
        raise ValueError("Duplicated depth result")
    for rule in RULES:
        for book in BOOKS:
            for role in ROLES:
                head = dict(arm=rule, book=book, role=role)
                for m in (30, 100):
                    samples = [observations[m, rule, seed][book][role] for seed in SEEDS]
                    for primary in ("role_late", "repeat"):
                        models, _, contrast = fit(*samples, dict(goods=m, **head), primary)
                        forecasts.extend(models)
                        contrasts.append(contrast)
                for seed in SEEDS:
                    for group in categories(30):
                        for mode in ("units", "equal"):
                            pick = dict(**head, seed=seed, weight=mode, group=group)
                            pair = (positions[m, rule, book, role, seed, group, mode] for m in (30, 100))
                            splits.append(split_row(pick, *pair))
    return dict(forecasts=forecasts, seed_contrasts=contrasts, splits=splits)


def inputs(root, fingerprints):
    check = root/"price_assortment_recheck.json"
    audit = json.loads(check.read_bytes())
    for name in ("summary", "delivery"):
        key = "macro" if name == "summary" else name
        if digest(root/f"price_assortment_{name}.json") != fingerprints[key]:
            raise ValueError("Historical report changed")
    if (any(digest(Path(p)) != v for p, v in audit["inputs"].items())
            or any(digest(Path(__file__).with_name(k)) != v for k, v in audit["methods"].items())):
        raise ValueError("Different chronological audit inputs or method")
    return audit, digest(check)


def publish(root, panels):
    """Export the same observations as the HTML, leaving signed controls alone."""
    files = {}
    for kind, rows in panels.items():
        path = root/f"price_chronology_{kind}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        files[path.name] = digest(path)
    return files


def refresh(root, narrow, wide, report, install):
    audit, signature = inputs(root, report["meta"])
    macro = json.loads((root/"price_assortment_summary.json").read_bytes())
    original = json.loads((root/"price_assortment_delivery.json").read_bytes())["results"]
    rows = {k: [] for k in ("panels", "groups", "delivery", "careers", "links")}
    results, details, observations = {}, {}, {}
    previous = {tag: pair["100"] for tag, pair in report["pairs"].items()}
    for m, base in ((30, narrow), (100, wide)):
        for seed in SEEDS:
            captured = {}
            for arm in RULES:
                name = f"{seed}_{arm}"
                prior, price, proofs = history(macro, base/name, root/"price_assortment_routes",
                                                root, seed, arm, m)
                if m == 30:
                    path = root/"price_assortment_forward"/f"30_{name}.json"
                    proofs[path.as_posix()] = digest(path)
                    raw = json.loads(path.read_bytes())
                else:
                    raw = prior
                if any(audit["inputs"].get(k) != h for k, h in proofs.items()):
                    raise ValueError("Unregistered shipment input")
                check_trace(raw, macro["pairs"][arm][str(seed)][str(m)], macro["native"], m)
                if source_check(raw["sources"], m) != audit["checks"][f"{m}_{name}"]:
                    raise ValueError("Production does not match the independent check")
                captured[arm] = raw, prior, price
            reference = np.sqrt(captured[RULES[0]][2] * captured[RULES[1]][2])
            for arm, (raw, prior, price) in captured.items():
                name = f"{seed}_{arm}"
                before = original[arm][str(seed)][str(m)]
                after = evaluate(raw, price, reference, m)
                corroborate(raw, prior, after, before, audit["narrow"][name] if m == 30 else None)
                results.setdefault(arm, {}).setdefault(str(seed), {})[str(m)] = after
                rec = summary(macro["pairs"][arm][str(seed)][str(m)], after, m)
                side = report["pairs"][name][str(m)]
                if not {"basket", "supply", "decision", "people", "trend"} <= side.keys():
                    raise ValueError("Missing non-route evidence")
                report["pairs"][name][str(m)] = dict(side, books=rec["books"], joint=rec["joint"])
                cells = observations[m, arm, seed] = {}
                extra = supplement(raw, base/name, eligibility=cells)
                append_panels(extra, rows, seed, arm, m)
                rows["links"].extend(dict(goods=m, seed=seed, arm=arm, **r) for r in extra["transfers"])
                details[f"{m}_{name}"] = dict(links=extra["links"], balances=extra["balances"])
    install(report, rows["panels"], rows["groups"], rows["delivery"])
    if any(report["pairs"][tag]["100"] != control for tag, control in previous.items()):
        raise ValueError("Recomputed 100-good results disagree with the signed controls")
    method = {name: digest(Path(__file__).with_name(name)) for name in (
        *METHODS, Path(__file__).name, "price_pause_routes.py", "price_assortment_view.py",
        "price_assortment_report.py", "price_assortment_recheck.py")}
    path = root/"price_assortment_chronology.json"
    derived = comparisons(observations, rows["panels"])
    csv_files = publish(root, rows)
    _atomic_write_json(path, dict(original=dict(report["meta"]), methods=method, recheck=signature,
                                  tables=csv_files, results=results, details=details, **rows, **derived))
    report["meta"].update(chronology=digest(path), recheck=signature)
