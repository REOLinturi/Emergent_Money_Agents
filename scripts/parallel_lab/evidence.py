"""Recompute the transferable numerical baselines without a GPU or a new simulation."""
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts.parallel_lab import budget, directed_receipts, directed_report, tower


def document(directory, tag):
    value = json.loads((directory/f"parallel_{tag}.json").read_bytes())
    if not value.get("complete"):
        raise ValueError(f"{tag}: unfinished experiment")
    for path, digest in value.get("deps", {}).items():
        name = path.replace("\\","/").rsplit("/",1)[-1]
        if (not name.startswith("parallel_g") or not name.endswith(".json") or
                sha256((directory/name).read_bytes()).hexdigest()!=digest):
            raise ValueError(f"{tag}: missing or changed input {name}")
    return value


def receipts(trace, by_day, source):
    if (trace["kernel"]!=source["device"] or trace["seed"]!=source["seed"] or
            trace["population"]!=source["panels"][0]["config"]["population"]):
        raise ValueError("This is not the measured economy")
    checks=trace["second_days"]
    if (len(checks)!=4 or len(trace["comparisons"])!=len(checks)-1 or
            len({(x["opening"],x["calendar"]) for x in checks})!=1 or
            any(t["day"]!=2 or t["losses"] for t in checks)):
        raise ValueError("Different initial conditions on replay")
    if ({p["from_day"] for p in trace["samples"]}!={500,1500,3000} or len(trace["samples"])!=3):
        raise ValueError("Incorrect receipt panels")
    sessions=[]
    for panel in trace["samples"]:
        first=panel["from_day"]
        if (panel["sha256"]!=by_day[first] or panel["n"]!=trace["population"] or
                [s["day"] for s in panel["samples"]]!=list(range(first+1,first+5))):
            raise ValueError("Mismatched receipt checkpoint")
        sessions.extend(panel["samples"])
    for item in sessions:
        events=item["receipts"]
        if (item["losses"] or item["balance"]["max_balance_share"]>1 or
                events["trades"]!=item["trades"] or sum(events["legs"])!=2*item["trades"] or
                sum(events["reverse_legs"])!=2*events["reverse_present"] or
                sum(events["bundles"])!=2*events["distinct_bundles"] or
                not all(len(events[k])==100 for k in ("legs","bundles","pairs","reverse_legs"))):
            raise ValueError("Inconsistent two-sided receipt counts")
    pooled=directed_receipts.weighted([s["receipts"] for s in sessions])
    if pooled!=trace["pooled"] or trace["losses"]:
        raise ValueError("Incorrect pooled shares")
    if "bridges" in trace:
        if any(c["changed_owners"] and not c["different_next_actor"] for c in trace["comparisons"]):
            raise ValueError("Check first counterparty service order")
        if directed_receipts.pool_bridges([s["bridge"] for s in sessions])!=trace["bridges"]:
            raise ValueError("Incorrect consecutive exchange counts")
    return dict(trades=pooled["trades"],rare_by_leg=pooled["legs"]["rare_fraction"],
                rare_by_pair_good=pooled["pairs"]["rare_fraction"],
                day_2_trades=[t["trades"] for t in checks],
                changed_owner_counts=[x["changed_owners"] for x in trace["comparisons"]],
                same_peer_g0=trace.get("bridges",{}).get("g0",{}).get("same_three"))


def check(directory):
    run = document(directory,"g60main")
    ref = tower.reference_window(run)
    kernels = {key:sha256(src.encode()).hexdigest() for key,src in tower.kernel_sources().items()}
    if (kernels["day"]!=ref["kernel"] or kernels["archive"]!=ref["archive"] or
            kernels["report"]!=ref["readout"] or ref["runtime"]!=tower.digest(tower.LAB/"day.py")):
        raise ValueError("The simulation source is not the measured revision")
    amounts = document(directory,"g61budget")
    study = document(directory,"g61report")
    reach = document(directory,"g61reach")
    mobility = document(directory,"g64mobility")
    held = document(directory,"g61held")
    phases = directed_report.phases(run)
    p = run["panels"][0]
    traffic = directed_report.partitions(held, p["archives"])
    if (phases["distinct_outgoing_pairs"]!=study["network"]["distinct_outgoing_pairs"] or
            traffic["trades"]!=study["traffic"]["trades"] or traffic["losses"]!=study["traffic"]["losses"]):
        raise ValueError("Inconsistent choices or receipts")
    by_day = {x["day"]:x["sha256"] for x in p["archives"]}
    if ({m["day"]:m["source"] for m in reach["samples"]}!=by_day or
            {m["cycle"]:m["archive"] for m in mobility["dates"]}!=by_day or
            len(by_day)!=6 or p["checks"][0]["day"]!=1500):
        raise ValueError("Different checkpoint cohorts")
    replays={tag:receipts(document(directory,tag),by_day,run)
             for tag in ("g65replay","g66bridges")}
    compiled=document(directory,"g63blackwell")
    if (compiled["target"]!="sm_120" or any(
            compiled["modules"][kind]["source"]!=value or not compiled["modules"][kind]["bytes"]
            for kind,value in kernels.items())):
        raise ValueError("Unexpected Blackwell source")
    clone=tower.compare(run, json.loads((directory/"parallel_g63clone20.json").read_bytes()))
    origin = {10000:"g58mid", 20000:"g60main", 50000:"g59fresh50", 100000:"g58fresh100"}
    seconds = {}
    for n,tag in origin.items():
        data = run if tag=="g60main" else document(directory, tag)
        panel = data["panels"][0]
        if panel["config"]["population"]!=n:
            raise ValueError("Incorrect population")
        direct = budget.economics(panel, data["pages"], data.get("half", False))
        measured = direct["filled"]["day_without_disk"]
        expected = amounts["runs"][str(n)]["filled"]["day_without_disk"]
        if not math.isclose(measured,expected,rel_tol=1.e-10):
            raise ValueError("Incorrect 101-210 speed")
        seconds[n]=measured
    seconds_all = budget.daily(p,101,3000)["day_without_disk"]
    observed = amounts["scenarios"]["20000"]["observation"]
    if not (math.isclose(observed["full_days"]["day_without_disk"],seconds_all) and
            math.isclose(run["total_with_startup"],observed["total_with_startup"])):
        raise ValueError("Incorrect total time")
    return dict(control=run["gpu"], actual_days=len(p["rows"]), seed=ref["seed"],
                seconds_per_day_101_210=seconds, seconds_20k_101_3000=seconds_all,
                seconds_20k_including_startup=run["total_with_startup"],
                directed_arcs=p["final"]["directed_arcs"], one_way=p["final"]["one_way"],
                replayed_receipts=traffic["trades"], rejected_gain_checks=traffic["losses"],
                contact_checks=traffic["contacts"], same_seed_replays=replays,
                fresh_checkout_seconds=clone["seconds_after"], blackwell_compile_only=True)


if __name__=="__main__":
    print(json.dumps(check(tower.ROOT/"experiment_results"), indent=2))
