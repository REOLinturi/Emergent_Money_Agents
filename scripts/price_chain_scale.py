"""Descriptive 3k vs 10k supply chain contrasts under common prices and goods."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_chain_indices import KEY, RULES
from scripts.price_distribution_report import GROUPS

SIZES = (3000, 10000)
SEEDS = (2129, 2131)
BOOKS = ("fifo", "lifo")
FIELDS = ("any_intermediary", "not_linked", "three_plus", "farm_hub", "farm_hub_mixed",
          "collector_wholesale", "collector_trade_joint", "dual_source", "full", "mixed_split")
MEASURES_EXTRA = ("at_least_2", "own", "unknown", "returned", "assembly_all_net_two_producers",
                  "assembly_immediate_net_two_producers", "passage_all_4_share",
                  "passage_all_4_funnel_effective", "passage_all_4_ends_effective",
                  "repeat_strict_farm_hub_late_share", "repeat_strict_farm_hub_matched_share",
                  "repeat_strict_collector_wholesale_late_share",
                  "repeat_strict_collector_wholesale_matched_share")


def summarize(table):
    """Dimensions are scale, seed, book. The two stock conventions are not two trials."""
    table = np.asarray(table, dtype=float)
    if table.shape != (2,2,2) or not np.isfinite(table).all():
        raise ValueError("Both scales, paired seeds and both books are required")
    diff = table[1]-table[0]
    means = table.mean(axis=2)
    changes = diff.mean(axis=1)
    return dict(small_2129=means[0,0], large_2129=means[1,0],
                small_2131=means[0,1], large_2131=means[1,1],
                delta_2129=changes[0], delta_2131=changes[1],
                seed_gap_small=abs(means[0,0]-means[0,1]),
                seed_gap_large=abs(means[1,0]-means[1,1]),
                min_delta=diff.min(), max_delta=diff.max(), mean_delta=diff.mean(),
                direction=("up" if diff.min()>1.e-10 else "down" if diff.max()< -1.e-10
                           else "flat" if np.abs(diff).max()<=1.e-10 else "mixed"))


def contrasts(rows, openings):
    """Do not compare common-cost weights from different economies as though they were fixed."""
    index = {tuple(r[k] for k in (*KEY,"order","group")):r for r in rows}
    if len(index)!=len(rows):
        raise ValueError("Duplicate observation")
    starts = sorted({(x["sample"],x["end"]) for x in rows if x["population"]==10000})
    cells = [(n,s,b) for n in SIZES for s in SEEDS for b in BOOKS]
    if not starts:
        raise ValueError("10k evidence missing")
    results = []
    for arm in RULES:
        for first,end in starts:
            keys = [(n,arm,s,first,end,b) for n,s,b in cells]
            available = {k[:-1] for k in keys}
            if not available <= openings.keys() or len({openings[k]["start"] for k in available})!=1:
                raise ValueError("Need the same opening date for each matched period")
            common = np.exp(np.mean([np.log(openings[k]["prices"]) for k in sorted(available)],axis=0))
            base = np.asarray(openings[keys[0][:-1]]["base"],dtype=float)
            if (not np.isfinite(common).all() or np.any(common<=0) or
                    not all(np.array_equal(openings[k]["base"],base) for k in available)):
                raise ValueError("Incompatible production costs or original baskets")
            def record(which, field, scheme, values):
                data = np.asarray(values).reshape(2,2,2)
                results.append(dict(policy=arm,first=first,end=end,group=which,
                                    field=field,scheme=scheme,**summarize(data)))
            for which,(lo,hi) in GROUPS.items():
                values = [index[k+(which,)] for k in keys]
                single = hi==lo+1
                for field in MEASURES_EXTRA:
                    if all(v.get(field) is not None for v in values):
                        record(which,field,"raw",[v[field] for v in values])
                if single:
                    for field in FIELDS + ("top_share","top_effective","top_material","origin_eff",
                                           "production_top","effective","reach_distant_material_maximum",
                                           "reach_distant_material_top","reach_distant_major_top"):
                        if all(v.get(field) is not None for v in values):
                            record(which,field,"raw",[v[field] for v in values])
                    continue
                goods = [[index[k+(f"g{i}",)] for i in range(lo,hi)] for k in keys]
                traced = np.array([[r["traced"] for r in side] for side in goods])
                fixed = common[lo:hi]*base[lo:hi]
                for label, w in (("units",traced),("equal",np.ones_like(traced)),
                                 ("one_cost",traced*common[lo:hi]),("one_basket",np.tile(fixed,(len(keys),1)))):
                    for field in FIELDS:
                        rates = np.array([[r[field] for r in side] for side in goods])
                        avg = np.sum(w*rates,axis=1)/np.sum(w,axis=1)
                        if label=="units":
                            np.testing.assert_allclose(avg,[v[field] for v in values],rtol=1.e-9,atol=1.e-10)
                        record(which,field,label,avg)
    return results


def compare(source, weights, output):
    raw = json.loads(source.read_bytes())
    documents = json.loads(weights.read_bytes())
    if documents["source"]!=digest(source):
        raise ValueError("Mismatched weights")
    openings = {tuple(r[k] for k in KEY):r for r in documents["windows"]}
    if len(openings)!=len(documents["windows"]):
        raise ValueError("Ambiguous prices")
    result = contrasts(raw["detail"],openings)
    _atomic_write_json(output.with_suffix(".json"),dict(script=digest(Path(__file__)),
                       source=digest(source), weights=digest(weights),rows=result))
    with output.with_suffix(".csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(len(result),"scale contrasts")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    compare(args.source,args.weights,args.out)
