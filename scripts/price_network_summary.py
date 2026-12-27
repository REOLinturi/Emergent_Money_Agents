"""Audit crossed experiments and aggregate within a seed pair before comparing pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_price_network import FIELDS, FUTURES, TARGETS
from scripts.price_network_direction import CHOICES
from scripts.run_price_network import PAIRS, POLICIES, WINDOWS, cases


def across(blocks):
    """Equal weight for each paired seed; no person-level significance tests."""
    if not blocks:
        raise ValueError("Missing groups")
    out = {}
    for pair, values in blocks.items():
        a = np.asarray(list(values), dtype=float)
        if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
            raise ValueError(f"Unidentified or invalid measurements for {pair}")
        out[str(pair)] = float(a.mean())
    data = np.array(list(out.values()))
    return dict(pairs=out, mean=float(data.mean()), low=float(data.min()),
                high=float(data.max()), positive=int((data > 0).sum()))


def same_keys(d, expected):
    if set(d) != set(expected):
        raise ValueError(f"Missing or unexpected: {set(d).symmetric_difference(expected)}")


def grouped(sets, read):
    return across({s:[read(k) for k in names] for s,names in sets.items()})


def slope(group, records, column):
    same_keys(records, [name for names in group.values() for name in names])
    for seed, names in group.items():
        if any(records[name]["omitted"] != seed for name in names):
            raise ValueError("Cross-validation leaked across a pair")
    return grouped(group, lambda name: records[name][column])


def reversal(normal, reverse):
    """The same last-minus-first ID contrast, not the last movers in both."""
    return dict(normal=normal, reverse=reverse, changing=(normal-reverse)/2,
                fixed=(normal+reverse)/2)


def contrast(group):
    def stats(x):
        return {k:across({s:[v[k] for v in rows] for s,rows in x.items()}) for k in (
            "spearman","mae_rank","shifted_quartile","retained_top","retained_low")}
    report = {}
    for f in ("talent","contact"):
        report[f] = stats({s:v[f] for s,v in group.items()})
    for item in group.values():
        if not np.isclose(sum(item["shares"].values()), 1., atol=1e-10,rtol=0.):
            raise ValueError("Factor shares do not sum to one")
    report["shares"] = {f:across({s:[v["shares"][f]] for s,v in group.items()})
                        for f in ("talent","contact","interaction")}
    report["contact_minus_talent"] = {
        k:across({s:[float(np.mean([x[k] for x in v["contact"]])
                             - np.mean([x[k] for x in v["talent"]]))] for s,v in group.items()})
        for k in report["contact"]}
    return report


def period(arm, groups, main, directional, t):
    def entry(name):
        return main["trials"][name]["windows"][str(t)]
    def level(k, stat):
        xs = {s:[entry(name)[k][stat] for name in names] for s,names in groups.items()}
        if any(v is None for vals in xs.values() for v in vals):
            if stat not in ("top","gini"):
                raise ValueError("Unexpected missing distribution data")
            return None
        return across(xs)
    totals = {k:{stat:level(k, stat) for stat in
                 ("mean","p10","median","p90","negative","zero","gini","top")} for k in FIELDS}
    shifts = {k:contrast({s:main["groups"][f"{arm}_{s}"][str(t)][k] for s in groups})
              for k in FIELDS}
    same = {}
    for kind in (*TARGETS,"living_log"):
        k,measurement = ("living","log_position") if kind=="living_log" else (kind,"position")
        same[kind] = {}
        for variant in ("raw","adjusted"):
            pairs = {}
            for s,names in groups.items():
                normal = entry(names[0])[k][measurement][variant]
                reverse = main["mirror"][names[0]]["windows"][str(t)][k][measurement][variant]
                pairs[s] = reversal(normal,reverse)
            same[kind][variant] = {label:across({s:[v[label]] for s,v in pairs.items()})
                                   for label in next(iter(pairs.values()))}
    versus = {k:{stat:across({s:[main["mirror"][names[0]]["versus_normal"][str(t)][k][stat]]
                             for s,names in groups.items()})
                  for stat in ("mae_rank","spearman","retained_top","retained_low")} for k in FIELDS}
    by_talent = {s:[directional["groups"][f"{arm}_{s}_{seed}"]["results"]
                    for seed in (s,second)] for s,second in PAIRS}
    metrics = [k+"_"+str(t) for k in ("living","fixed","income","equal_units")]
    if t in (40,100):
        metrics.append("degree_"+str(t))
    opportunity = {k:{target:across({s:[row[k][target] for row in rows] for s,rows in by_talent.items()})
                      for target in ("adjusted","per_ten","complement_sd")} for k in metrics}
    return dict(levels=totals, factors=shifts, position=same, reversed=versus, offers=opportunity,
                income_living=grouped(groups,lambda name:entry(name)["income_living"]))


def future(arm, groups, main, directional, t):
    lagged = {}
    prediction = {}
    for k in TARGETS:
        metrics = ("partners","trades","direct","complement","constraint","redundancy",
                   "closure","peer_living","peer_income","top_living","top_income")
        lagged[k] = {m:grouped(groups,lambda name:main["trials"][name]["lagged"][str(t)][k][m])
                     for m in metrics}
        forecast = main["forecast"][f"{arm}_{t}_{k}"]
        same_keys(forecast,[name for names in groups.values() for name in names])
        if any(forecast[name]["omitted"]!=s for s,names in groups.items() for name in names):
            raise ValueError("Wrong validation set")
        prediction[k] = {
            level:{stat:grouped(groups,lambda name:forecast[name]["levels"][level][stat])
                   for stat in ("r2","delta","mae")} for level in
            ("innate","invitations","previous","size","mix","bridging","partners")}
    peers = {}
    for who in ("living_top","living_bottom","income_top","income_bottom"):
        peers[who] = dict(coverage={
            stat:grouped(groups,lambda name:directional["coverage"][name][who][stat])
            for stat in ("eligible","share","exposed")})
        for choice in CHOICES:
            metrics = directional["peers"][f"{arm}_{t}_{who}_{choice}"]
            peers[who][choice] = {m:slope(groups,metrics,m) for m in (
                "train_slope","observed_slope","mse_reduction","relative_gain")}
    return dict(lagged=lagged,prediction=prediction,peers=peers)


def summarize(main, directional):
    ids = [case.name for case in cases(PAIRS)]
    same_keys(main["trials"], ids)
    same_keys(directional["checks"], ids)
    same_keys(main["mirror"], [name for name in ids[::4]])
    for name in ids:
        if main["trials"][name]["checks"] != directional["checks"][name]:
            raise ValueError(f"Different populations for {name}")
    for file,h in directional["method"].items():
        if digest(Path(__file__).with_name(file)) != h or main["files"].get(file,h) != h:
            raise ValueError(f"Different network method {file}")
    checks = {}
    for group in ("trials","mirror"):
        evidence = [v["checks"] for v in main[group].values()]
        sha = {v["native"] for v in evidence}
        if len(sha)!=1 or len({v["manifest"] for v in evidence})!=len(evidence):
            raise ValueError("Inconsistent build or repeated trial")
        checks[group] = dict(count=len(evidence), native=sha.pop(),
                             transactions=sum(v["transactions"] for v in evidence),
                             confirmed=sum(v["confirmed"] for v in evidence),
                             max_fraction=max(v["max_error_fraction"] for v in evidence))
    report = dict(checks=checks,policies={})
    for arm in POLICIES:
        groups = {pair[0]:[e.name for e in cases([pair],[arm])] for pair in PAIRS}
        path = {str(t):period(arm,groups,main,directional,t) for _,t in WINDOWS}
        future_windows = {str(t):future(arm,groups,main,directional,t) for _,t in FUTURES}
        persistence = {k:{stat:grouped(groups,lambda name:main["trials"][name]["within"][k][stat])
                          for stat in ("spearman","retained_top","retained_low","mae_rank")}
                       for k in FIELDS}
        report["policies"][arm] = dict(windows=path,future=future_windows,persistence=persistence)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, required=True)
    p.add_argument("--direction", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        results = summarize(json.loads(args.main.read_bytes()),json.loads(args.direction.read_bytes()))
        results.update(source=digest(args.main),direction=digest(args.direction),script=digest(Path(__file__)))
        print(results["checks"],flush=True)
        _atomic_write_json(args.out,results)
