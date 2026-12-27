"""Descriptive paired comparisons for the personal-basket trials.

A unit is an independent starting seed, not a step or a trade. Compare a
treatment to the same seed first. For scale only, also report the typical
absolute gap between two distinct reference seeds (not independent pairs).
No hypothesis test, promotion rule or model parameter is inferred here.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.parallel_lab.phenomena import METRICS, episodes_of


def ratio(a, b):
    return float(a / b) if b else None


def swing(xs, width, offset, decline=.10, rebound=.10):
    """Count alternating *local* declines and recoveries with hysteresis.

    A bounce need not reach the record high. It must start after the observed
    decline and be measured against the subsequent minimum. Do not count
    nested recessions or extrapolate an unfinished decline.
    """
    if width < 1 or offset < 0 or not 0 < decline < 1 or rebound <= 0:
        raise ValueError("Invalid turning point parameters")
    n = (len(xs) - offset) // width
    if n < 2:
        return None
    curve = np.asarray(xs[offset:offset+n*width], float).reshape(n, width).mean(axis=1)
    if np.any(curve <= 0) or not np.isfinite(curve).all():
        raise ValueError("Expected finite positive block levels")
    events = []
    top = 0
    low = None
    for i, current in enumerate(curve):
        if low is None:
            if current > curve[top]:
                top = i
            elif current <= curve[top] * (1.-decline):
                low = i
        elif current < curve[low]:
            low = i
        elif current >= curve[low] * (1.+rebound):
            events.append((top, low, i))
            top, low = i, None
    if low is not None:
        events.append((top, low, None))
    back = [(bottom-peak)*width for peak,bottom,_ in events]
    return dict(count=len(events), bounces=sum(t is not None for _, _, t in events),
                worst=float(max((1.-curve[l]/curve[h] for h,l,_ in events), default=0.)),
                descent=median(back) if back else None)


def features(panel, burn):
    rows = panel["rows"]
    n = panel["config"]["population"]
    series = rows[burn:]
    data = {}
    for key in METRICS:
        values = np.asarray([r[key] for r in series], dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f"Bad series {key}")
        data["mean."+key] = float(values.mean())
        data["last."+key] = float(values[-50:].mean())
        data["sd."+key] = float(values.std())
    for key in ("living_standard_mean", "living_standard_median", "production_total", "accepted_trade_volume"):
        x = [r[key] for r in series]
        for width, offset in ((5, 0), (10, 0), (10, 5), (20, 0)):
            full = episodes_of(x, width, offset)
            turn = swing(x, width, offset)
            if turn is not None:
                signal = f"{width}_{offset}.{key}"
                for metric in ("worst", "count", "recovered"):
                    data["record."+metric+"."+signal] = full[metric]
                for metric in ("worst", "count", "bounces"):
                    data["local."+metric+"."+signal] = turn[metric]
    audits = [r for r in panel["audits"] if r["cycle"] > panel["start"]+burn]
    if not audits:
        raise ValueError("Need at least one post-burn audit")
    count = lambda key: sum(a[key] for a in audits)
    data.update({
        "sample.basic_missing": sum(a["delivered"]["missing"] for a in audits)/(n*len(audits)),
        "sample.different_buyers_goods": ratio(count("multiple_receivers_goods"),count("consumption_payments")),
        "sample.broad_rare_over_broad": ratio(count("rare_multiple"),count("multiple_receivers_goods")),
        "sample.broad_positions": ratio(count("broad_positions"),count("paying_positions")),
    })
    for outcome, reported in (("mean","living_standard_mean"), ("p10","living_standard_p10"),
                              ("median","living_standard_median"), ("fixed","fixed_basket_living_standard_median")):
        delivered = [a["delivered"][outcome] for a in audits]
        paired_rows = [rows[a["cycle"] - panel["start"] - 1][reported] for a in audits]
        data["delivered."+outcome] = float(np.mean(delivered))
        data["same_dates."+outcome] = float(np.mean(paired_rows))
        data["difference."+outcome] = float(np.mean(np.subtract(delivered,paired_rows)))
    if audits and all("goods" in a for a in audits):
        for k in audits[0]["work"]:
            data["work."+k]=float(np.mean([a["work"][k] for a in audits]))
        for kind in ("payment","transfer"):
            for key in ("all","rare","other"):
                group=[a["goods"][kind][key] for a in audits]
                prefix=f"{kind}.{key}."
                def value(k):
                    return sum(x[k] for x in group)
                data[prefix+"relay"]=ratio(value("relay"),value("out"))
                data[prefix+"cross"]=ratio(value("cross"),value("out"))
                data[prefix+"people"]=value("people")/(n*len(group))
                data[prefix+"positions"]=ratio(value("obliged"),value("positions"))
                data[prefix+"by_good"]=value("mean_good")/len(group)
    times = [r["step"] for r in rows if r["step"] is not None]
    timed = [r for r in series if r["step"] is not None]
    if times and timed:
        data["time.mean"] = sum(times)/len(times)
        data["time.median"] = median(times)
        data["time.mature"] = sum(r["step"] for r in timed)/len(timed)
        data["time.us_per_trade"] = ratio(sum(r["step"] for r in timed)*1e6,
                                          sum(r["accepted_trade_count"] for r in timed))
    return data


def paired(reference, variant):
    if len(reference) != len(variant) or not reference:
        raise ValueError("Expected a complete set of same-seed pairs")
    if any(v is None or not np.isfinite(v) for v in [*reference,*variant]):
        return None
    differences = [b-a for a,b in zip(reference, variant)]
    spread = [abs(a-b) for a,b in combinations(reference, 2)]
    middle = median(abs(x) for x in differences)
    baseline = median(spread) if spread else None
    return dict(reference=reference, variant=variant, changes=differences,
                a=median(reference), b=median(variant), positive=sum(v>0 for v in differences),
                negative=sum(v<0 for v in differences), paired_bias=median(differences),
                shift=middle, reference_gap=baseline, gap_ratio=ratio(middle, baseline),
                median_factor=median(v/b for v,b in zip(variant,reference)) if min(reference)>0 else None)


def audit_totals(panels):
    sample = [item for p in panels for item in p["audits"]]
    return dict(steps=len(sample), trades=sum(a["trades"] for a in sample),
                max_fraction_of_rounding_allowance=max(a["balance"] for a in sample),
                worst_loss=max(a["worst_fraction"] for a in sample),
                rounded_losses=sum(a["losses"] for a in sample),
                rounded_quantity=sum(a["rounded_up"] for a in sample))


def desk_totals(panels):
    d = np.asarray([p["desk"] for p in panels], dtype=np.float64).sum(axis=0).tolist()
    queue = np.asarray([p["queue"] for p in panels], dtype=np.float64).sum(axis=0)
    if (queue.ndim!=2 or queue.shape[1]!=5 or len(d)!=18 or
            not np.isfinite(d).all() or not np.isfinite(queue).all() or
            np.any(np.asarray(d)<0) or np.any(queue<0) or
            d[0]<len(panels) or d[0]>d[1] or d[5]>d[1] or d[7]>d[6] or d[13]>d[14] or
            d[13]!=sum(r["accepted_trade_count"] for p in panels for r in p["rows"]) or
            not np.array_equal(queue.sum(axis=0), [d[1],d[13],d[9]+d[10],d[14],d[7]]) or
            d[1] != sum(p["config"]["population"]*len(p["rows"]) for p in panels)):
        raise ValueError("Incomplete owner coverage")
    return dict(groups=d[0], turns=d[1], mean_width=ratio(d[1],d[0]), size_biased_width=ratio(d[2],d[1]),
                parallel_turns=ratio(d[5],d[1]), mean_group_peak=ratio(d[4],d[1]),
                locks=d[6], contended=d[7], contended_share=ratio(d[7],d[6]), sum_thread_wait_s=d[8]*1e-9,
                stale_stock=d[9], stale_link=d[10], previous_different_owner=d[11],
                changed_amount_or_prior_trade=d[12], successes=d[13], attempts=d[14],
                turn_s=d[3]*1e-9, publication_s=d[15]*1e-9, closing_s=d[16]*1e-9,
                positions=[dict(position=i, visits=row[0], sales_per_turn=ratio(row[1], row[0]),
                                updates_per_turn=ratio(row[2],row[0]), accepted_share=ratio(row[1],row[3]))
                           for i,row in enumerate(queue.tolist()) if row[0]])

def validate(panel, meta):
    rows = panel["rows"]
    start, steps = panel["start"], meta["steps"]
    if [r["cycle"] for r in rows] != list(range(start+1, start+steps+1)):
        raise ValueError("Noncontiguous trajectory")
    c = panel["config"]
    for k in ("goods", "acquaintances", "active_acquaintances", "supply_candidates", "demand_candidates"):
        if c[k] != 100:
            raise ValueError(f"Incomplete 100/100: {k}")
    audit = meta["audit_interval"]
    expect = [i for i in range(1,steps+1) if i in (1,steps) or audit and i % audit == 0]
    if [r["cycle"]-start for r in panel["audits"]] != expect or (
            [r["cycle"]-start for r in rows if r["step"] is None] != expect):
        raise ValueError("Incorrect audit/timing boundary")
    for record in panel["audits"]:
        if (not all(np.isfinite(record["delivered"][k]) and record["delivered"][k]>=0
                    for k in ("mean","p10","median","fixed","missing"))
                or record["delivered"]["missing"]>c["population"]
                or not (0 <= record["balance"] <= 1.) or not (0 <= record["worst_fraction"] <= 1.e-5)
                or not (0 <= record["rare_multiple"]<=record["multiple_receivers_goods"]
                        <=record["consumption_payments"]<=record["trades"])
                or not (0 <= record["broad_positions"]<=record["paying_positions"]
                        <=record["consumption_payments"])):
            raise ValueError("Invalid physical balance or payment count")
        if record["trades"] != rows[record["cycle"]-start-1]["accepted_trade_count"]:
            raise ValueError("Unaccounted trades")


def compare(data, anchor="live"):
    """Match only within the same policy, seed, starting point and horizon."""
    arms = data["controls"]
    if anchor not in arms or len(set(arms)) != len(arms) or len(arms)<2:
        raise ValueError("Need distinct treatments with an anchor")
    grouped = {arm:{} for arm in arms}
    for panel in data["panels"]:
        validate(panel, data)
        by_seed = grouped[panel["arm"]]
        source = panel["source"]
        if source in by_seed:
            raise ValueError("Duplicate seed or starting point")
        by_seed[source] = panel
    sources = sorted(grouped[anchor])
    if not sources or any(sorted(g) != sources for g in grouped.values()):
        raise ValueError("Unpaired source")
    seeds = [grouped[anchor][key]["config"]["seed"] for key in sources]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Repeated populations are not independent seeds")
    for key in sources:
        start = grouped[anchor][key]
        for group in grouped.values():
            if start["config"] != group[key]["config"] or start["start"] != group[key]["start"]:
                raise ValueError("Confounded comparison")
    # All rows in the across-seed calculation must refer to the same model.
    base = grouped[anchor][sources[0]]
    for key in sources:
        sample = grouped[anchor][key]
        if (sample["start"] != base["start"] or
                dict(sample["config"], seed=None) != dict(base["config"], seed=None)):
            raise ValueError("Do not treat different policies or starting ages as seed variation")
    panels = {k:[g[s] for s in sources] for k,g in grouped.items()}
    fe = {k:[features(p,data["burn"]) for p in v] for k,v in panels.items()}
    pairs = {}
    for arm in arms:
        if arm == anchor:
            continue
        keys = sorted(set.intersection(*(set(row) for row in fe[arm]+fe[anchor])))
        pairs[arm] = {k:paired([row[k] for row in fe[anchor]],[row[k] for row in fe[arm]]) for k in keys}
    return dict(sources=sources, anchor=anchor, workers=data["workers"],
                burn=data["burn"], steps=data["steps"], population=base["config"]["population"],
                start=base["start"], pairs=pairs,
                audits={k:audit_totals(p) for k,p in panels.items()},
                desks={k:desk_totals(p) for k,p in panels.items() if all("desk" in r for r in p)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--anchor",default="live")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists() or args.input.resolve() == args.out.resolve():
        parser.error("Choose a separate output")
    data = json.loads(args.input.read_bytes())
    summary = compare(data, args.anchor)
    _atomic_write_json(args.out,dict(scope=__doc__, script=digest(Path(__file__)),
                                     source_file=str(args.input), sha256=digest(args.input), **summary))
    for arm, scores in summary["pairs"].items():
        print(arm, summary["sources"])
        for k in ("mean.living_standard_mean", "mean.living_standard_gini",
                  "record.worst.10_0.living_standard_mean", "local.bounces.10_0.living_standard_mean",
                  "mean.rare_goods_exchange_media_share","sample.broad_rare_over_broad",
                  "time.mean"):
            row=scores.get(k)
            if row:
                print(k, *(f"{row[x]:.6g}" for x in ("a","b","paired_bias")),
                      f"+{row['positive']}/-{row['negative']}")


if __name__ == "__main__":
    main()
