"""Audit and aggregate mutually exclusive gates per supplier, product and basket."""
import argparse
from collections import Counter
import json
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_shelf_friction import REASONS, KEYS, sources

STAGES = ("consumption", "inventory")
LEADERS = ("earlier", "fastest")
GROUPS = {"all": range(30), "g0": range(1), "rare": range(8), "common": range(8,30)}


def verify(v):
    if (set(v) != set(KEYS) or not all(type(count) is int and count >= 0 for count in v.values())
            or sum(v[k] for k in REASONS) + v["late"] != v["available"]
            or v["available"] > v["wanted"] or v["actual"] > v["actual_margin"]
            or v["strict_cost"] > v["net_both"]
            or v["net_both"] != v["both_needed"]+v["x_only"]+v["y_only"]+v["either"]
            or v["price_open"] != (v["small"]+v["leg_only"]+v["net_both"]+v["actual"])
            or v["price_open"]+v["refused"]+v["no_overlap"]+v["no_room"]+v["no_payment"]
                +v["late"] != v["available"]
            or v["price_limited_by_friction"] > v["price_open"]+v["refused"]):
        raise ValueError("Nonexclusive opportunity counts")
    for leg in ("x", "y"):
        rest = v["net_"+leg] - v[leg+"_only"] - v["either"]
        if not 0 <= rest <= v["leg_only"]:
            raise ValueError("Inconsistent one-sided test")


def metrics(v):
    """Use a case once even if two different payments could work."""
    verify(v)
    trials = v["available"]-v["late"]
    matching = trials - v["no_payment"] - v["no_room"]
    def share(k, d=trials):
        return v[k]/d if d else None
    return dict(counts=dict(v), eligible=trials, matching=matching,
                cost_share=share("strict_cost"), either_share=share("either"),
                x_share=share("net_x"), y_share=share("net_y"),
                cost_if_matching=share("strict_cost", matching),
                cost_if_open=share("strict_cost", v["price_open"]),
                acceptance_if_pay=(matching/(trials-v["no_payment"])
                                   if trials > v["no_payment"] else None))


def read(file, demand, method):
    shadow = json.loads(file.read_bytes())
    original = demand/file.name
    if (shadow["inputs"]["demand"] != digest(original)
            or shadow["inputs"]["methods"] != method):
        raise ValueError("Changed inputs or measurement code")
    prior = json.loads(original.read_bytes())
    if not (prior["goods"] == 30 and prior["contacts"] == 100
            and prior["first"]+49 == prior["cycle"]):
        raise ValueError("Incompatible scale")
    if set(shadow["results"]) != set(LEADERS):
        raise ValueError("Unknown group")
    for leader, rows in shadow["results"].items():
        if len(rows) != 30:
            raise ValueError("Not all products measured")
        for g, (new, old) in enumerate(zip(rows, prior["results"][leader], strict=True)):
            if new["agent"] != old["agent"] or new["good"] != g or new["good"] != old["good"]:
                raise ValueError("Different supplier")
            for stage in STAGES:
                entry = new[stage]
                if (set(entry) != {k+s for k in KEYS for s in ("","_turns")}
                        or entry["wanted"] != old[stage]["wants"]
                        or entry["available"] != old[stage]["stocked"]
                        or any(not 0 <= entry[k+"_turns"] <= min(50,entry[k]) for k in KEYS)):
                    raise ValueError("Inconsistent counts")
                verify({k:entry[k] for k in KEYS})
    return shadow,prior


def report(rows):
    out = {}
    for leader in LEADERS:
        for name, products in GROUPS.items():
            stages = {}
            total = Counter()
            for stage in STAGES:
                counts = Counter()
                for r in rows:
                    for g in products:
                        row = r["results"][leader][g][stage]
                        counts.update({k:row[k] for k in KEYS})
                stages[stage] = metrics(counts)
                total.update(counts)
            stages["both"] = metrics(total)
            out.setdefault(leader,{})[name] = stages
    return out


def run(root, demand):
    inputs = {}
    groups = {}
    rows = []
    planned = {(n,end,rule,seed) for n,end in ((3000,500),(10000,500),(3000,3000))
               for rule in ("buffer-hold","stocked-hold")
               for seed in ((2129,) if end == 3000 else (2129,2131))}
    method = sources()
    profile = None
    for f in sorted(root.glob("*.json")):
        shadow, old = read(f, demand, method)
        if profile is not None and shadow["inputs"]["native"] != profile:
            raise ValueError("Mixed native builds")
        profile = shadow["inputs"]["native"]
        n, seed, rule, start, end = f.stem.split("_")
        case = (int(n),int(end),rule,int(seed))
        if (case not in planned or old["population"] != int(n) or old["cycle"] != int(end)
                or old["first"] != int(start) or Path(old["folder"]).name != seed+"_"+rule):
            raise ValueError(f"Unmatched case: {f}")
        planned.remove(case)
        inputs[f.name] = dict(sha=digest(f),trades=old["trades"],demand=shadow["inputs"]["demand"])
        groups.setdefault(f"{n}_{end}_{rule}",[]).append(shadow)
        rows.append(shadow)
    if planned:
        raise ValueError(f"Incomplete set {planned}")
    return dict(script=digest(Path(__file__)), inputs=inputs,native=profile,methods=method,
                groups={k:report(group) for k,group in groups.items()}, total=report(rows),
                trades=sum(d["trades"] for d in inputs.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("experiment_results/price_shelf_friction"))
    p.add_argument("--demand", type=Path, default=Path("experiment_results/price_supplier_demand"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out, run(args.root,args.demand))
