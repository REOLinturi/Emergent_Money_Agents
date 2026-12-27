"""Report recurring supply duties with the same denominator before and after thresholds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_summary import SEEDS, POLICIES as CORE, categories
from scripts.price_sale_days import POLICIES, JOBS, EXAMPLE, METHODS, verify, END, FIRST


def panel(items, role, unit, equal):
    values = [d["jobs"][role][unit] for d in items]
    size = np.array([d["total"] for d in values])
    outside = np.array([d["late"] for d in items])
    if (not len(size) or not np.isfinite([size, outside]).all() or np.any(outside <= 0)
            or np.any(size < 0) or np.any(size > outside*(1+1.e-9))):
        raise ValueError("Invalid sample sizes")
    positive = size > 0
    fields = ["any", "qty_tenth", "qty_one", "qty_ten"]
    for test in ("days", "material"):
        for period in (1, 3, 5):
            fields.extend([f"prior_{test}_{period}", f"both_{test}_{period}"])
    if role in JOBS[:2] and unit=="person":
        fields.append("all_vintages")

    def pct(a, denom):
        keep = denom > 0
        if not keep.any():
            return None
        return float(np.mean(a[keep]/denom[keep]) if equal else a.sum()/denom.sum())

    result = dict(products=len(items), observed=int(positive.sum()), share=pct(size, outside),
                  active=sum(v["active"] for v in values), recurring=sum(v["recurring"] for v in values))
    for field in fields:
        a = np.array([v[field] for v in values])
        if (not np.isfinite(a).all() or np.any(a < 0.) or np.any(a > size*(1+1.e-9) + 1.e-6)
                or np.any(a[~positive] != 0)):
            raise ValueError("Impossible repeat volume")
        result[field] = pct(a, size)
    stable = np.array([v["both_material_3"] for v in values])
    result["stable_external"] = pct(stable, outside)
    result["with_stable"] = int((stable > 0.).sum())
    result["stable"] = sum(v["count_material_3"] for v in values)
    if not 0 <= result["stable"] <= result["recurring"] <= result["active"]:
        raise ValueError("Incompatible repeat counts")
    if positive.any():
        for sequence in (("qty_ten","qty_one","qty_tenth","any"),
                         ("both_days_5","both_days_3","both_days_1","any"),
                         ("prior_days_5","prior_days_3","prior_days_1","any"),
                         ("both_material_5","both_material_3","both_material_1","qty_one"),
                         ("prior_material_5","prior_material_3","prior_material_1","qty_one"),
                         ("both_material_3","prior_material_3","prior_days_3"),
                         ("both_material_3","both_days_3","prior_days_3")):
            if np.min(np.diff([result[k] for k in sequence])) < -1.e-9:
                raise ValueError("Non-nested material sales")
    return result


def summarize(raw, m, arm, seed):
    data = raw["products"]
    ends = np.array(raw["ends"])
    if (set(data) != set(POLICIES) or len(ends)!=END-FIRST+1 or np.any(np.diff(ends)<0)
            or np.any(ends % 2) or ends[-1] != raw["observed"]["trades"]*2
            or raw["attempts"] < raw["observed"]["trades"]):
        raise ValueError("Missing or repeated transactions")
    for book, rows in data.items():
        if ([r["good"] for r in rows] != list(range(m))
                or [r["unit"] for r in rows] != [(g+1)**2 for g in range(m)]):
            raise ValueError("Invalid goods or units of consumption")
        for group, indexes in categories(m).items():
            selection = [rows[g] for g in indexes]
            for job in JOBS:
                for unit in ("person", "link"):
                    for weight in ("units", "equal"):
                        detail = panel(selection, job, unit, weight == "equal")
                        yield dict(goods=m, arm=arm, seed=seed, book=book, group=group, job=job,
                                   identity=unit, weight=weight, **detail)


def study(base, results, tmp, names, report):
    files, samples, examples, details = {}, [], {}, {}
    for folder in names:
        arm = folder.name.split("_", 1)[1]
        seed = int(folder.name.split("_", 1)[0])
        if seed not in SEEDS or arm not in (*CORE, "pause-hold"):
            raise ValueError("Unexpected history")
        control, stamp = verify(folder, results, tmp)
        m = stamp["manifest"]["dimensions"][1]
        tag = f"{m}_{folder.name}"
        if tag in samples:
            raise ValueError("Duplicate sample")
        path = base/f"{tag}.json"
        raw = json.loads(path.read_bytes())
        if raw["inputs"] != stamp or raw["observed"] != control["supplier_meta"]:
            raise ValueError("Mismatch between trade record and physical reference")
        files[path.as_posix()] = digest(path)
        samples.append(tag)
        details[tag] = dict(attempts=raw["attempts"], **raw["observed"])
        examples[tag] = {}
        for book in POLICIES:
            links = raw["products"][book][EXAMPLE[0]]["jobs"]["collector_wholesale"]["link"]
            examples[tag][book] = dict(first=links["first"], second=links["second"])
        yield from summarize(raw, m, arm, seed)
    report.update(inputs=files, samples=samples, cases=details, examples=examples,
                  methods={k:digest(Path(__file__).with_name(k)) for k in
                           (*METHODS, Path(__file__).name, "price_assortment_summary.py")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders", type=Path, nargs="+", required=True)
    p.add_argument("--traces", type=Path, default=Path("experiment_results/price_sale_days"))
    p.add_argument("--results", type=Path, default=Path("experiment_results"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tmp", type=Path, default=Path("tmp"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        table = {}
        panels = list(study(opt.traces, opt.results, opt.tmp, opt.folders, table))
        csv_file = opt.out.with_suffix(".csv")
        with csv_file.open("w", encoding="utf-8", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=[*panels[0].keys()], lineterminator="\n")
            out.writeheader()
            out.writerows(panels)
        _atomic_write_json(opt.out.with_suffix(".json"), dict(**table, panels=panels, csv=digest(csv_file)))
        print(len(panels), "role checks", flush=True)
