"""Audit shared directed deliveries, not the sum of FIFO and LIFO flows."""
import argparse
import csv
import json
from pathlib import Path

from scripts.acceptance_history import digest
from scripts.price_distribution_report import ASSEMBLY, GROUPS, REPEAT_ROLES

BASIC = ("sales","union","repeated","pooled","pooled_repeat","links","regular",*ASSEMBLY)


def both_bounds(size, left, right, chosen=None):
    """Intersection of two unnamed subsets with up to one linked observation."""
    linked = 0
    if chosen is not None:
        a,b = map(int, chosen)
        linked = a*b
        size -= 1
        left -= a
        right -= b
    if not 0 <= min(left,right) <= max(left,right) <= size:
        raise ValueError("Impossible delivery counts")
    return linked+max(0,left+right-size), linked+min(left,right)


def verify(sale, fifo, lifo, role):
    counts = {k:sale[k] for k in BASIC}
    if not all(type(v) is int and v>=0 for v in counts.values()):
        raise ValueError("Invalid count")
    n = counts["sales"]
    prefix = "repeat_strict_"+role+"_"
    if (fifo[prefix+"shipments"]+lifo[prefix+"shipments"] != n+counts["union"] or
            counts["union"] < n or
            min(fifo[prefix+"shipments"],lifo[prefix+"shipments"]) < n or
            min(fifo[prefix+"repeated_shipments"],lifo[prefix+"repeated_shipments"]) < counts["repeated"] or
            not 0 <= counts["regular"] <= counts["links"] <= n or
            counts["regular"]>counts["repeated"] or
            any(counts[k]>n for k in ASSEMBLY)):
        raise ValueError("Conflicting shared-sales accounts")
    kept = None
    if n:
        f,l = sale["fifo_path"], sale["lifo_path"]
        kept = sale["required"]
        if not set(kept).issubset(ASSEMBLY) or len(kept)!=len(set(kept)):
            raise ValueError("Inconsistent witness flags")
        if (f["route"][1:3]!=l["link"] or l["route"][1:3]!=l["link"] or
                not 0 < l["net"] <= l["gross"]*(1.+1.e-10)):
            raise ValueError("Contradictory link or amount")
        for book,part,value in ((fifo,f,sale["fifo_used"]),(lifo,l,sale["lifo_used"])):
            if (not (book["sample"]+book["end"]-1)//2 < part["birth"] <= part["use"] <= book["end"]
                    or not part["first"] < l["serial"] < part["last"]
                    or not 0 < part["parcel_net"] <= value*(1.+1.e-9) + 1.e-7
                    or not 0 < value <= l["net"]*(1.+1.e-8)+1.e-6
                    or not all(0<=idx<book["population"] for idx in part["route"])
                    or len(part["route"])!=len(set(part["route"]))):
                raise ValueError("Inconsistent shipment witness")
        if bool(sale["pooled_example"] and sale["repeat_example"])!=bool(counts["pooled_repeat"]):
            raise ValueError("Wrong example priority")
    code = None if not n else (sale["pooled_example"],sale["repeat_example"])
    low,high = both_bounds(n, counts["pooled"], counts["repeated"], code)
    if not low<=counts["pooled_repeat"]<=high:
        raise ValueError("Impossible joint count")
    for mode in ("repeated","pooled","pooled_repeat"):
        for feature in ("two_sellers","two_producers","other_10_direct"):
            sample = None
            if n:
                selected = {"pooled":code[0],"repeated":code[1],"pooled_repeat":all(code)}
                sample = selected[mode],feature in kept
            lo,hi = both_bounds(n, counts[mode], counts[feature], sample)
            counts[mode+"_"+feature+"_min"] = lo
            counts[mode+"_"+feature+"_max"] = hi
    return counts


def combine(raw):
    keys = ("population","policy","seed","sample","end")
    index = {tuple(r[k] for k in (*keys,"order","group")):r for r in raw["detail"]}
    if len(index)!=len(raw["detail"]):
        raise ValueError("Duplicate observations")
    results = []
    used = set()
    for window in raw["windows"].values():
        sample = window["consensus"]
        base = {k:sample[k] for k in keys}
        key = tuple(base.values())
        if key in used or len(sample["goods"]) != 30:
            raise ValueError("Unexpected overlap or goods count")
        used.add(key)
        for role in REPEAT_ROLES:
            goods = [verify(r[role], *[index[(*key,b,f"g{i}")] for b in ("fifo","lifo")], role)
                     for i,r in enumerate(sample["goods"])]
            for group,(lo,hi) in GROUPS.items():
                # Bound each good separately before counting, never after pooling goods.
                counts = {k:sum(g[k] for g in goods[lo:hi]) for k in goods[0]}
                results.append(dict(**base,group=group,role=role,**counts))
    if used!={k[:-2] for k in index}:
        raise ValueError("Unmatched window")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    rows=combine(json.loads(args.source.read_bytes()))
    with args.out.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "shipment checks, source",digest(args.source),"result",digest(args.out))


if __name__=="__main__":
    main()
