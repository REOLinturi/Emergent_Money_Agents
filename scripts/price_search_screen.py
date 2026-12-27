"""Compare two orders of the same state, never the clocks of different economies."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest


def matched_panel(panel, repeats):
    evidence = panel["equality"]
    if (not all(evidence[k] is True for k in ("equal", "live", "control_live"))
            or min(evidence[k] for k in ("fields", "arrays", "counters")) < 1
            or panel["cold_prices"]):
        raise ValueError("Incomplete equality check or artificial price state")
    trials = panel["trials"]
    if len(trials) != repeats or repeats < 4 or repeats % 2:
        raise ValueError("Use balanced alternating pairs")
    by_order = {"control": [], "candidate": []}
    pairs = []
    for i, t in enumerate(trials):
        a, b = t["control"], t["candidate"]
        first = "candidate" if i % 2 else "control"
        if t["first"] != first or not all(isfinite(x) and x > 0 for x in (a, b)):
            raise ValueError("Invalid pair or execution order")
        if not isclose(a / b, t["ratio"], rel_tol=1.e-13):
            raise ValueError("Different time ratio")
        pairs.append(a / b)
        by_order[first].append(a / b)
    wins = sum(r > 1 for r in pairs)
    for k in ("control", "candidate", "ratio"):
        if not isclose(median(t[k] for t in trials),panel["medians"][k],rel_tol=1.e-13):
            raise ValueError("Different median")
    if panel["wins"] != wins:
        raise ValueError("Wrong number of wins")
    # This is a gate for another test, not a significance test.
    directions = {k:median(r) for k,r in by_order.items()}
    center = median(pairs)
    mad = median(abs(r-center) for r in pairs)
    return dict(cycle=panel["cycle"]+1, sha256=panel["state_sha256"], repeats=repeats,
                control=panel["medians"]["control"], candidate=panel["medians"]["candidate"],
                ratio=center, wins=wins, by_order=directions, mad=mad, equality=evidence,
                repeat=(wins*4 >= 3*repeats and min(directions.values()) > 1
                        and center > 1+max(.02, mad)),
                slower=(wins*4 <= repeats and max(directions.values()) < 1
                        and center < 1-max(.02, mad)))


def screen(folder, tags):
    if not tags or len(set(tags))!=len(tags):
        raise ValueError("Supply unique test names")
    output, source = {}, {}
    same_base = None
    for tag in tags:
        readings = {}
        chain = None
        for kind in ("hot", "small"):
            path = folder / f"price_bench_{tag}_{kind}.json"
            data = json.loads(path.read_bytes())
            source[path.name] = digest(path)
            if (data["priority"]!=64 or data["workers"]!=8 or data["candidate"]==data["control"]):
                raise ValueError("Unexpected environment or self-comparison")
            keys = (data["control"], data["candidate"], data["scope"])
            if chain is not None and keys != chain:
                raise ValueError("Library or timing changed between populations")
            chain = keys
            expected = (10000,100,100) if kind=="hot" else (3000,30,100)
            if [r["cycle"] for r in data["panels"]] != ([15,50,250] if kind=="hot" else [490]):
                raise ValueError("Wrong states in panel")
            for r in data["panels"]:
                cfg = r["config"]
                if (tuple(cfg[k] for k in ("population","goods","acquaintances")) != expected
                        or cfg["active_acquaintances"]!=100):
                    raise ValueError("Wrong size or truncated contact range")
                readings[str(r["cycle"]+1)] = matched_panel(r, data["repeats"])
        current = (chain[0], chain[2], [(k,v["sha256"],v["equality"]["trades"]) for k,v in readings.items()])
        if same_base is not None and current != same_base:
            raise ValueError("Do not pool different controls or checkpoints")
        same_base = current
        output[tag] = dict(panels=readings,binary=chain[1],
                           repeat=all(readings[k]["repeat"] for k in ("51","251")),
                           check_regression=[k for k in readings if readings[k]["slower"]])
    return dict(scope=same_base[1], control=same_base[0], files=source, tests=output)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--folder",type=Path,default=Path("experiment_results"))
    arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--tags",nargs="+",required=True)
    args = arg.parse_args()
    result = screen(args.folder,args.tags)
    _atomic_write_json(args.out,result)
    for key,test in result["tests"].items():
        print(key,"repeat",test["repeat"],"slower",test["check_regression"],
              *(round(v["ratio"],4) for v in test["panels"].values()))
