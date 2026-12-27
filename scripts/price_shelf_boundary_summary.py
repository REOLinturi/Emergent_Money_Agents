"""Audit opening versus closing decisions for the same selected suppliers and offers."""
import argparse
from collections import Counter
import json
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_shelf_boundaries import validate_counts
from scripts.price_shelf_summary import GROUPS, LEADERS, STAGES, run as verify_friction


def check(row, end):
    validate_counts(row)
    if row["still_wanted"] != end["available"] or row["last_y_waiver"] != end["net_y"]:
        raise ValueError("Closing quote mismatch")
    # Rare and common payment sets overlap: a buyer may have either option.
    for at in ("first", "last"):
        n = row[at+"_y_waiver"]
        r, c = row[at+"_rare_waiver"], row[at+"_common_waiver"]
        if not max(r, c) <= n <= r+c:
            raise ValueError("Payment categories do not cover the union")
    if (row["first_barter"] + row["first_y_waiver"] > row["first_stocked"]
            or row["missed_only_g0"] > row["g0_possible"]
            or row["missed_only_rare"] + row["missed_mixed"] > row["rare_possible"]
            or row["g0_used"] > row["g0_possible"]
            or row["rare_used"] > row["missed_only_rare"] + row["missed_mixed"]
            or row["neither_accepted"] + row["initially_acceptable"] > row["both_stocked"]
            or row["neither_has_payment"] > row["neither_accepted"]
            or row["last_g0_only_y"] + row["last_common_waiver"] > row["last_y_waiver"]):
        raise ValueError("Impossible payment boundary")


def metrics(c):
    validate_counts(c)
    def rate(k, base):
        return c[k] / c[base] if c[base] else None
    return dict(counts=dict(c),
                opening_possible=rate("first_barter", "first_stocked"),
                possible_then=rate("initial_deal", "still_wanted"),
                unfilled=rate("missed", "still_wanted"),
                unfilled_if_possible=rate("missed", "initial_deal"),
                paid_elsewhere=rate("missed_paid_elsewhere", "missed_depleted"),
                depleted=rate("missed_depleted", "missed"),
                all_offers_gone=rate("missed_offers_zero", "missed_depleted"),
                spare_g0=rate("last_g0_waiver", "still_wanted"),
                spare_rare=rate("last_rare_waiver", "still_wanted"),
                spare_either=c["last_rare_waiver"]+c["last_common_waiver"]-c["last_y_waiver"])


def report(rows):
    out = {}
    for pick in LEADERS:
        out[pick] = {}
        for group, goods in {**GROUPS, "g29": [29]}.items():
            both = Counter()
            values = {}
            for stage in STAGES:
                data = Counter()
                for run in rows:
                    for g in goods:
                        data.update(run[pick][g][stage])
                values[stage] = metrics(data)
                both.update(data)
            values["both"] = metrics(both)
            out[pick][group] = values
    return out


def run(root, earlier, demand, summary):
    evidence = verify_friction(earlier, demand)
    if json.loads(summary.read_bytes()) != evidence:
        raise ValueError("Earlier friction analysis changed")
    source = Path(__file__).with_name("price_shelf_boundaries.py")
    scripts = dict(script=digest(source), patch=digest(source.with_suffix(".patch")))
    if set(evidence["inputs"]) != {p.name for p in root.glob("*.json")}:
        raise ValueError("Incomplete or unexpected sample")
    groups, rows, hashes = {}, [], {}
    native = None
    for name, old in sorted(evidence["inputs"].items()):
        path = root/name
        data = json.loads(path.read_bytes())
        if native is None:
            native = data["inputs"]["native"]
        if data["inputs"] != dict(**scripts, native=native, demand=old["demand"],
                                  friction=old["sha"], methods=evidence["methods"]):
            raise ValueError(f"{name}: different decisions, definitions or native build")
        end = json.loads((earlier/name).read_bytes())["results"]
        result = data["results"]
        if set(result) != set(LEADERS):
            raise ValueError("Unknown sampling rule")
        for pick in LEADERS:
            for a,b in zip(result[pick],end[pick],strict=True):
                if a["good"] != b["good"] or a["agent"] != b["agent"]:
                    raise ValueError("Supplier or product changed")
                for stage in STAGES:
                    check(a[stage],b[stage])
        n, _, arm, _, finish = path.stem.split("_")
        hashes[name] = digest(path)
        groups.setdefault(f"{n}_{finish}_{arm}", []).append(result)
        rows.append(result)
    return dict(script=digest(Path(__file__)), earlier=digest(summary), inputs=hashes,
                native=native, methods=scripts, trades=evidence["trades"], total=report(rows),
                groups={k: report(v) for k,v in groups.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("experiment_results/price_shelf_boundaries"))
    p.add_argument("--earlier", type=Path, default=Path("experiment_results/price_shelf_friction"))
    p.add_argument("--demand", type=Path, default=Path("experiment_results/price_supplier_demand"))
    p.add_argument("--summary", type=Path, default=Path("experiment_results/price_shelf_summary.json"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out, run(args.root, args.earlier, args.demand, args.summary))
