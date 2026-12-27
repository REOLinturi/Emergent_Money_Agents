"""Identify the people and dates behind recurrent assembly in verified barter records."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.observe_price_chains import history as decisions
from scripts.price_assortment_delivery import RULES, SEEDS, history, joint_counts
from scripts.price_assortment_summary import categories
from scripts.price_chain_repeats import CHANNELS, BOUND_FIELDS
from scripts.price_collection_joint import FIRST, MID, END, START

SCOPES = ("pooled_repeat","pooled_same_prior")
LIMITS = ("all","two_producers","other_10_direct","three_producers")


def transfer_dates(settled, counts):
    """IDs count physical legs starting at one, including payments, not production."""
    if len(counts)!=END-START or min(counts)<0 or not all(isinstance(k,int) for k in counts):
        raise ValueError("Invalid daily counts")
    cutoff = np.cumsum(counts,dtype=np.int64)*2
    if cutoff[-1]!=2*settled:
        raise ValueError("Wrong number of shipments")
    def locate(leg):
        if not isinstance(leg,int) or not 1<=leg<=cutoff[-1]:
            raise ValueError("Unknown directed leg")
        return int(START+1+np.searchsorted(cutoff,leg,side="left"))
    return locate


def enumerate_links(goods, date, n):
    """All second-leg shipments both pooled and recurrent in the two physical books."""
    rows = []
    seen = {}
    for g,r in enumerate(goods):
        for role in CHANNELS:
            examples = r[role]["examples"]
            for scope in SCOPES:
                v = r[role]["counts"][scope]
                group = [e for e in examples if scope==SCOPES[0] or e["past_common"]>0]
                if (len(group)!=v["count"] or len({(e["sender"],e["receiver"]) for e in group})!=v["links"]
                        or len({e["id"] for e in group})!=len(group)
                        or any(sum(k in e["required"] for e in group)!=v[k] for k in BOUND_FIELDS[1:])):
                    raise ValueError("Incorrect pooled shipment membership")
                np.testing.assert_allclose(sum(r["net"] for r in group), v["net"],rtol=1.e-10,atol=1.e-10)
            for e in examples:
                old = e["previous"]
                actor,peer = e["sender"],e["receiver"]
                if not (0<=actor<n and 0<=peer<n and actor!=peer and e["past_common"]>=0
                        and (old is not None)==(e["past_common"]>0)
                        and set(e["required"]).issubset(BOUND_FIELDS[1:])
                        and 0.<e["net"]<=e["gross"]
                        and 0.<min(e["fifo"],e["lifo"])<=max(e["fifo"],e["lifo"])<=e["net"]*(1.+1.e-8)+1.e-6):
                    raise ValueError("Invalid parties or evidence")
                ordered = (g,actor,peer)
                for k in (old,e["id"]):
                    if k is not None and seen.setdefault(k,ordered)!=ordered:
                        raise ValueError("Same shipment used for different links")
                late,early = date(e["id"]),date(old) if old is not None else None
                if not (MID<late<=END and (early is None or FIRST<=early<=MID)):
                    raise ValueError("Shipment outside the lot's time window")
                rows.append(dict(good=g,role=role,**{k:v for k,v in e.items() if k!="required"},
                                 **{k:k in e["required"] for k in BOUND_FIELDS[1:]},
                                 late=late,early=early,span=late-early if early is not None else None))
    return rows


def breadth(ids):
    # Counts, not unlike units of different goods. A concentration of one denotes a single link.
    counts = list(Counter(ids).values())
    if not counts:
        return dict(n=0,effective=None,largest=None)
    n = sum(counts)
    return dict(n=len(counts), effective=n*n/sum(v*v for v in counts), largest=max(counts)/n)


def persistence(rows):
    spans,active = {},{}
    for r in rows:
        k = r["good"],r["sender"],r["receiver"]
        active.setdefault(k,set()).add(r["late"])
        if r["span"] is not None:
            spans[k] = max(spans.get(k,0),r["span"])
    return dict(count=len(rows),senders=breadth(r["sender"] for r in rows),
                receivers=breadth(r["receiver"] for r in rows),
                goods=breadth(r["good"] for r in rows),
                people_pairs=breadth((r["sender"],r["receiver"]) for r in rows),
                links=breadth((r["good"],r["sender"],r["receiver"]) for r in rows),
                repeated_late_days=sum(len(days)>1 for days in active.values()),
                prior_links=len(spans),span25=sum(gap>=25 for gap in spans.values()),
                span40=sum(gap>=40 for gap in spans.values()),
                span_median=float(np.median(list(spans.values()))) if spans else None,
                span_max=max(spans.values(),default=None),
                witness=max((r for r in rows if r["span"] is not None),
                            key=lambda r:(r["span"],r["id"]),default=None))


def summarize(rows, m, totals):
    report = {}
    for name,ids in categories(m).items():
        report[name] = {}
        for role in CHANNELS:
            views = {}
            for scope in SCOPES:
                pool = [r for r in rows if r["role"]==role and r["good"] in ids
                        and (scope==SCOPES[0] or r["span"] is not None)]
                group = {k:persistence([r for r in pool if k=="all" or r[k]]) for k in LIMITS}
                ref = totals[name][role][scope]
                if (group["all"]["links"]["n"]!=ref["links"]
                        or any(group[k]["count"]!=ref["count" if k=="all" else k] for k in LIMITS)):
                    raise ValueError("Recurrent relationships do not reproduce the original counts")
                views[scope] = group
            report[name][role] = views
    return report


def process(raw, n, folder):
    r = raw["routes"]
    panel = decisions(folder,START+1,END)
    daily = [panel[k][0]["accepted_trade_count"] for k in range(START+1,END+1)]
    date = transfer_dates(r["settled"],daily)
    rows = enumerate_links(raw["joint"],date,n)
    return rows, summarize(rows,len(raw["joint"]),joint_counts(raw["joint"]))


def run(opt):
    root,folder = opt.results,opt.results/"price_assortment_routes"
    path = root/"price_assortment_summary.json"
    rec = json.loads(path.read_bytes())
    proofs = {path.as_posix():digest(path)}
    if not opt.control:
        master = root/"price_assortment_delivery.json"
        text = json.loads(master.read_bytes())
        if text["macro"]!=digest(path):
            raise ValueError("Wrong catalogue summary")
        proofs[master.as_posix()] = digest(master)
    index,all_rows = {},[]
    for m,where in ((30,opt.narrow),(100,opt.wide)):
        if opt.control and m==100:
            continue
        for arm in RULES:
            for seed in SEEDS:
                tag = f"{seed}_{arm}"
                base = where/tag
                raw,_,signatures = history(rec,base,folder,root,seed,arm,m)
                proofs.update(signatures)
                expected = joint_counts(raw["joint"])
                if not opt.control and (text["results"][arm][str(seed)][str(m)]["joint"]!=expected
                        or any(text["inputs"][k]!=v for k,v in signatures.items())):
                    raise ValueError("Mismatched delivery trial")
                events,report = process(raw,10000,base)
                for r in events:
                    all_rows.append(dict(arm=arm,seed=seed,goods=m,**r))
                index[f"{m}_{tag}"] = report
    methods = {k:digest(Path(__file__).with_name(k)) for k in
               (Path(__file__).name,"price_assortment_delivery.py","price_collection_joint.py",
                "observe_price_chains.py","price_chain_ledger.rs","price_chain_repeats.py")}
    if not all_rows:
        raise ValueError("No pooled pairs in any history")
    target = opt.out.with_suffix(".csv")
    with target.open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(all_rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    _atomic_write_json(opt.out.with_suffix(".json"),
                       dict(inputs=proofs,methods=methods,control=opt.control,events=len(all_rows),
                            table=digest(target),results=index))
    print(len(index),"complete panels,",len(all_rows),"role observations",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    p.add_argument("--control",action="store_true",help="Rehearse the four archived 30-good histories.")
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args)
