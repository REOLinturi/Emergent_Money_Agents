"""Matched comparisons of autonomous contact books. A seed is one observation.

Read complete runs, not partial status files. Report the last network
separately from time averages; group paired differences by seed. An
exchange-media score is not a direct count of payments.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.parallel_lab.phenomena import describe


def read(path):
    data = path.read_bytes()
    obj = json.loads(data)
    if "gpu" not in obj:
        # The CPU harness predates the final flag. Require a complete
        # block of declared arms for each seed and a final receipt audit.
        if (not obj["panels"] or not obj["controls"] or
                {p["arm"] for p in obj["panels"]}!=set(obj["controls"]) or
                any(len(p["rows"])!=obj["steps"] or not p["audits"] or
                    p["audits"][-1]["cycle"]!=obj["steps"] for p in obj["panels"])):
            raise ValueError(f"{path}: incomplete CPU experiment")
    elif not obj.get("complete"):
        raise ValueError(f"{path}: incomplete run")
    return obj, sha256(data).hexdigest()


def summarize(p, gpu, start, tail):
    rows = p["rows"]
    n = len(rows)
    if (p["start"] or not 1 <= tail <= n-start or start < 0 or
            [r["cycle"] for r in rows] != list(range(1,n+1))):
        raise ValueError("Expected complete, contiguous, from-scratch histories")
    end = p["checks"][-1] if gpu else p["audits"][-1]
    graph = end["network" if gpu else "graph"]
    arcs = graph["directed_arcs"]
    if arcs != 100*p["config"]["population"] or graph["one_way"]+2*graph["mutual_pairs"] != arcs:
        raise ValueError("Incomplete final contact books")
    data = describe(rows, start)
    m = describe(rows, n-tail)["mean"]
    m.update(last_one_way=graph["one_way"]/arcs, last_top_one_pct=graph["top_one_pct_share"],
             last_overlap=graph["avg_overlap"], last_max_incoming=graph["max_incoming"],
             last_caller_added=graph.get("caller_added",0))
    drops = data["drawdowns"]
    for field in ("living_standard_mean", "production_total", "accepted_trade_volume"):
        for spec in ("5/0","10/0","10/5","20/0"):
            trial = drops[field][spec]
            if trial:
                for key in ("count","worst","recovered"):
                    m[f"{field}_{key}_{spec}"] = trial[key]
    if gpu:
        if len(p["clocks"])!=n or any(q["start"]!=i for i,q in enumerate(p["clocks"])):
            raise ValueError("Clock/date mismatch")
        t = p["clocks"][-tail:]
        m["sales_one_way"] = sum(q["directed_trades"] for q in t)/max(sum(q["accepted"] for q in t),1)
        m["retry_share"] = sum(q["stale"] for q in t)/max(sum(q["stale"]+q["proposed"] for q in t),1)
        m["last_private_recognition"] = end.get("caller_memory",{}).get("mean_transparency") or float(
            p["config"]["initial_transparency"])
    if not np.isfinite(list(m.values())).all():
        raise ValueError("Non-finite summaries")
    return m


def stats(a):
    if not a:
        raise ValueError("Need a seed")
    return {key:dict(mean=float(np.mean([r[key] for r in a])),
                     minimum=float(min(r[key] for r in a)),
                     maximum=float(max(r[key] for r in a)),
                     by_seed=[float(r[key]) for r in a]) for key in sorted(a[0])}


def contrast(left, right):
    if not left or left.keys()!=right.keys():
        raise ValueError("Unpaired seed set")
    return stats([{k:left[s][k]-right[s][k] for k in left[s].keys() & right[s].keys()}
                  for s in sorted(left)])


def compare(paths, burn, tail):
    if burn<0 or tail < 1:
        raise ValueError("Invalid analysis dates")
    report = dict(scope=__doc__, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                  burn=burn, tail=tail, runs={}, arms={}, effects={})
    groups = {}
    common = None
    for path in paths:
        obj, code = read(path)
        gpu = "gpu" in obj
        report["runs"][str(path)] = code
        for p in obj["panels"]:
            config = p["config"]
            if any(config[key]!=100 for key in ("goods", "acquaintances", "active_acquaintances",
                                                 "demand_candidates", "supply_candidates")):
                raise ValueError("Changed scale or missing alternatives")
            control = {k:v for k,v in config.items() if k!="seed"}
            settings = (control,len(p["rows"]))
            if common is not None and settings!=common:
                raise ValueError("Different parameters or duration")
            common = settings
            if gpu:
                name = "gpu_"+("r" if p["recognise"] else "")+p["mode"].lower()
                if "gpu_width" in report and p["width"]!=report["gpu_width"]:
                    raise ValueError("Different market schedules")
                report["gpu_width"] = p["width"]
            else:
                name = "cpu_"+dict(deskown16="own", deskbothways16="both",
                                   deskvisits16="visits", deskday16="previous")[p["arm"]]
            arm = groups.setdefault(name,{})
            seed = config["seed"]
            if seed in arm:
                raise ValueError("Duplicate arm and seed")
            arm[seed] = summarize(p, gpu, burn, tail)
    if common is None:
        raise ValueError("Missing trials")
    report["config"], report["days"] = common
    seeds = report["seeds"] = sorted(next(iter(groups.values())))
    for arm, runs in groups.items():
        if sorted(runs)!=seeds:
            raise ValueError("Missing run in seed block")
        report["arms"][arm] = stats([runs[s] for s in seeds])
    contrasts = (("both","own"),("rboth","rown"),("rboth","both"),("rown","own"))
    tests = [("gpu_"+a,"gpu_"+b) for a,b in contrasts]
    tests += [("cpu_both","cpu_previous"),("cpu_both","cpu_own"),
              ("gpu_own","cpu_own"),("gpu_both","cpu_both")]
    for a,b in tests:
        if a in groups and b in groups:
            report["effects"][a+"-"+b] = contrast(groups[a],groups[b])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--burn",type=int,default=100)
    parser.add_argument("--tail",type=int,default=120)
    parser.add_argument("inputs",nargs="+",type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    result = compare(args.inputs,args.burn,args.tail)
    result["complete"] = True
    _atomic_write_json(args.out,result)
    for name, row in result["arms"].items():
        print(name,*[round(row[key]["mean"],5) for key in ("last_one_way", "last_max_incoming",
              "living_standard_mean","living_standard_gini","rare_goods_exchange_media_share")])


if __name__=="__main__":
    main()
