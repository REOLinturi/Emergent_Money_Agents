"""Cross-check and publish decision thresholds and repeat distribution roles."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_summary import SEEDS, categories
from scripts.price_assortment_view import chart, embed
from scripts.price_pause_routes import RULE, gate
from scripts.price_sale_day_summary import summarize
from scripts.price_sale_days import POLICIES, JOBS, EXAMPLE, FIRST, MID, END
from scripts.price_ladder import labels, rungs
from scripts.price_ladder_followup import HORIZON

LEVELS = ("all", "lower", "focal", "higher", "grid", "stayed", "stayed_focal", "held_focal", "held")
CHECKS = {"rise":"actual_up", "unchanged":"actual_same", "cut":"actual_down",
          "step_50_margin_50":"p_up", "padded":"v_up", "ceiling_funded":"effective_block",
          "blocked":"blocked", "replacement":"replacement", "expense":"uncovered"}


def count(sample, field):
    return int(sample[field]) if sample else 0


def validate_decisions(records, turns):
    # The first history is a complete trajectory; the second is an independent replay.
    d, x = records["decisions"], records["households"]
    b = turns["budgets"]
    cohorts = x["cohorts"]
    people = x["people"]
    samples = d["samples"]
    if (b["turns"] != people*x["days"] or x["days"] != 50 or b["n"] != people or people != 10000
            or b["days"] != x["days"] or x["horizon"] != HORIZON
            or x["eligible_days"] != x["days"]-HORIZON
            or turns["decisions"] != records["observed"]["decisions"]
            or turns["trades"] != records["observed"]["trades"]
            or len(d["modes"]) != x["days"] or d["first"] != float(rungs()[64])
            or set(samples) != set(LEVELS) or samples["all"]["turns"] != b["turns"]):
        raise ValueError("Wrong baseline, trial or sample size")
    n = d["counts"]
    if (n["start"]+n["arrived"] != n["end"]+n["left"]
            or count(samples["focal"], "people") != n["ever_focal"]
            or count(samples["stayed_focal"], "people") > n["start"]-n["left"]
            or count(samples["stayed"], "people") != count(cohorts["constant"], "people")
            or count(samples["stayed_focal"], "people") != count(cohorts["constant64"], "people")
            or sum(count(cohorts[k], "people") for k in ("constant","moved")) != people
            or cohorts["all"]["people"] != people):
        raise ValueError("Persons are not conserved")
    all_days = samples["all"]
    np.testing.assert_allclose([all_days[f] for f in CHECKS],
                               [b["groups"]["all"][f] for f in CHECKS.values()],
                               rtol=2.e-12, atol=1.e-12)
    for k, s in samples.items():
        if s is None:
            continue
        scores = [s[key] for key in labels().values()]
        board = np.array(scores).reshape((3, 3))
        if (not np.isfinite(board).all() or board.min() < 0 or board.max() > 1
                or np.any(np.diff(board, axis=1) < -1e-12)
                or np.any(np.diff(board, axis=0) < -1e-12)
                or s["covered"] + 1.e-12 < board[0, 0]
                or s["ceiling_funded"] + board[0, 0] > s["covered"] + 1.e-12
                or s["turns"] <= 0 or not 0 < s["people"] <= min(s["turns"], people)
                or abs(s["rise"]+s["cut"]+s["unchanged"]-1.) > 1.e-12):
            raise ValueError(f"{k}: invalid joint decision bounds")
    first = x["promotions"]["first"]
    if count(first["all"], "turns") != count(x["promotions"]["all"]["all"], "people"):
        raise ValueError("Duplicate first promotion")
    for group in x["promotions"].values():
        rows = {k:count(r, "turns") for k,r in group.items()}
        if (rows["all"] != rows["denied"] + rows["permitted"]
                or rows["denied"] != rows["ceiling"] + rows["headroom"]):
            raise ValueError("Different promotion denominators")
        for r in group.values():
            if r is not None and (r["funded"] != 1. or r["sustained_all"] > r["sustained"]
                                  or r["sustained"] > r["retained"] or r["any_deep"] > r["any_miss"]):
                raise ValueError("Impossible realized outcomes")


def validate_sale_rows(rows):
    dims = ("book","group","identity","weight","job")
    keyed = {tuple(r[k] for k in dims):r for r in rows}
    keys = {(b,c,i,w,j) for b in POLICIES for c in categories(100)
            for i in ("person","link") for w in ("equal","units") for j in JOBS}
    if len(keyed) != len(rows) or set(keyed) != keys:
        raise ValueError("Incomplete or duplicate sale summary")
    for key, r in keyed.items():
        b,c,i,w,j = key
        p = keyed[b,c,"person",w,j]
        witness = keyed[b,c,i,"units",j]
        if (not np.isclose(r["share"],p["share"],rtol=0.,atol=1.e-10)
                or any(r[k] != witness[k] for k in
                       ("active","stable","recurring","observed","with_stable","products"))):
            raise ValueError("Inconsistent role and sale denominators")
        for field in ("any","prior_material_3","both_material_3","stable_external"):
            if ((r[field] is None) != (p[field] is None)
                    or (r[field] is not None and r[field] > p[field]+1.e-9)):
                raise ValueError("A repeat pair is not a repeat person")
        if w == "units" and r["observed"]:
            np.testing.assert_allclose(r["stable_external"], r["share"]*r["both_material_3"],
                                       rtol=1.e-10, atol=1.e-12)
    return keyed


def compact(sales):
    fields = ("observed","with_stable","products","active","recurring","stable","share","any",
              "prior_material_3","both_material_3","both_material_1","both_material_5",
              "both_days_3","qty_one","stable_external")
    return {".".join(keys):{k:r[k] for k in fields}
            for keys,r in validate_sale_rows(sales).items()}


def sale_example(record, summary):
    """Check the selected product and link against the signed per-good evidence."""
    g, sender, peer = EXAMPLE
    if set(summary) != set(POLICIES):
        raise ValueError("Missing assignment for collection pair")
    days = {}
    for book in POLICIES:
        product = record["products"][book][g]
        link = product["jobs"]["collector_wholesale"]["link"]
        if (product["good"] != g or product["unit"] != (g+1)**2
                or summary[book] != {k:link[k] for k in ("first", "second")}):
            raise ValueError("Pair not found in the original sale ledger")
        days[book] = {}
        for key, start, stop, total in (("first", FIRST, MID, "earlier"), ("second", MID+1, END, "total")):
            values = link[key]
            if (any(not isinstance(d, str) or not d.isdecimal() or str(int(d)) != d
                    or not start <= int(d) <= stop or not np.isfinite(q) or q <= 0
                    for d,q in values.items())
                    or sum(values.values()) > link[total]*(1.+1.e-9)+1.e-6):
                raise ValueError("Incorrect sale date or amount")
            days[book].update({int(d):v for d,v in values.items()})
    return dict(good=g, sender=sender, receiver=peer, baseline=(g+1)**2,
                amounts=[dict(day=d, **{b:days[b].get(d, 0.) for b in POLICIES})
                         for d in sorted(set().union(*days.values()))])


def load_methods(path):
    doc = json.loads(path.read_bytes())
    for k,v in doc["methods"].items():
        if Path(k).name != k or digest(Path(__file__).with_name(k)) != v:
            raise ValueError(f"Different method: {k}")
    return doc


def trajectories(macro, primary):
    if macro["native"] != primary["native"] or set(primary["results"]) != set(map(str, SEEDS)):
        raise ValueError("Mixed configurations")
    for seed in SEEDS:
        cases = primary["results"][str(seed)]["cases"]
        for m, labels_ in ((30,"AV"),(100,"APV")):
            for label in labels_:
                arm = RULE[label]
                stats = cases[label]["stats"] if m==100 else macro["pairs"][arm][str(seed)]["30"]
                if label != "P" and stats != macro["pairs"][arm][str(seed)][str(m)]:
                    raise ValueError("Different controls")
                if Path(stats["source"]).name != f"{seed}_{arm}" or stats["goods"] != m:
                    raise ValueError("Mislabelled history")
                yield m, label, seed, stats


def generate(root):
    paths = {k:root/f"price_{k}.json" for k in ("assortment_summary","pause_comparison",
                                                "pause_routes","sale_day_apv")}
    macro, primary, routes, ledger = map(load_methods, paths.values())
    if (routes["arms"] != "APV" or routes["gate"] != gate(primary)
            or routes["inputs"][paths["pause_comparison"].as_posix()] != digest(paths["pause_comparison"])
            or digest(paths["sale_day_apv"].with_suffix(".csv")) != ledger["csv"]
            or any(digest(Path(p))!=v for p,v in routes["inputs"].items())):
        raise ValueError("Changed inputs for production and sale dates")
    cases, seen = {}, []
    inputs = {p.as_posix():digest(p) for p in paths.values()}
    for m, label, seed, stats in trajectories(macro, primary):
        arm, path = RULE[label], Path(stats["source"])
        tag = f"{m}_{path.name}"
        location = root/"price_sale_days"/f"{tag}.json"
        data = json.loads(location.read_bytes())
        stamp = data["inputs"]
        origin = Path(stamp["reference"])
        if (digest(location) != ledger["inputs"][location.as_posix()]
                or stamp["manifest"]["source"] != path.as_posix()
                or stamp["manifest"]["history"] != stats["meta"]
                or stamp["manifest"]["native"] != primary["native"]
                or stamp["manifest"]["dimensions"] != [10000,m,100]
                or stamp["original"] != digest(origin)
                or data["observed"] != {k:v for k,v in ledger["cases"][tag].items() if k != "attempts"}
                or data["attempts"] != ledger["cases"][tag]["attempts"]):
            raise ValueError("Wrong decisions or history")
        top = json.loads(origin.read_bytes())
        if top["supplier_meta"] != data["observed"] or top["inputs"] != stamp["manifest"]:
            raise ValueError("Incompatible chronological record")
        if m == 30:
            focus = root/"price_assortment_focus"/f"{tag}.json"
            inputs[focus.as_posix()] = digest(focus)
            anchor = json.loads(focus.read_bytes())
            if (anchor["inputs"]["source"] != path.as_posix()
                    or anchor["inputs"]["history"] != stats["meta"]):
                raise ValueError("Wrong earlier record")
            counters = anchor["observed"]
        else:
            counters = primary["results"][str(seed)]["cases"][label]["turns"]
        validate_decisions(data, counters)
        trend, _ = chart(path, stats, top["routes"], m)
        cells = list(summarize(data, m, arm, seed))
        if cells != [p for p in ledger["panels"] if (p["goods"],p["arm"],p["seed"]) == (m,arm,seed)]:
            raise ValueError("Changed sale panel")
        sales = compact(cells)
        witness = sale_example(data, ledger["examples"][tag])
        cases[f"{seed}.{m}.{label}"] = dict(arm=arm, goods=m, seed=seed, trend=trend,
                    outcomes=stats["summary"]["401-500"], products=stats["products"]["451-500"]["groups"],
                    history=data["observed"], attempts=data["attempts"], sales=sales,
                    households=data["households"], decisions=data["decisions"], example=witness)
        seen.append(tag)
    if (sorted(seen) != sorted(ledger["samples"]) or len(set(seen)) != 10
            or len(ledger["panels"]) != 1920):
        raise ValueError("Not the planned ten arms")
    return dict(cases=cases, inputs=inputs, examples=ledger["examples"],
                methods={name:digest(Path(__file__).with_name(name)) for name in
                         (Path(__file__).name, "price_assortment_view.py", "price_ladder_view.html")})


def flatten(results):
    for case in results["cases"].values():
        meta = {k:case[k] for k in ("seed","goods","arm")}
        for name, row in case["decisions"]["samples"].items():
            fields = ("people","turns","rise","cut","unchanged","ceiling_funded","covered",
                      "replacement","expense","padded", *labels().values())
            yield dict(**meta, sample=name, **{k:row[k] if row is not None else None for k in fields})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--out",type=Path,default=Path("experiment_results/price_ladder"))
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        result = generate(args.results)
        template = Path(__file__).with_name("price_ladder_view.html")
        page = embed(template.read_text(encoding="utf-8"), result)
        records = list(flatten(result))
        table = args.out.with_suffix(".csv")
        with table.open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        target = args.out.with_suffix(".html")
        target.write_text(page, encoding="utf-8", newline="\n")
        _atomic_write_json(args.out.with_suffix(".json"), dict(**result, csv=digest(table), html=digest(target)))
        print(len(result["cases"]), "histories", len(records), "threshold checks", flush=True)
