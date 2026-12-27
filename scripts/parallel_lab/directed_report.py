"""One-way address selections, measured churn and traffic on later trade days.

Postprocessing only. No raw friend IDs or third-party rankings are passed
into a decision. A reciprocal relationship is counted as two directed arcs.
Elapsed-time accounting is conditional on the specified device and policy.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.parallel_lab.budget import read, contact_limits


def ratio(a,b):
    return float(a/b) if b else None


def interval(panel,lo,hi):
    days=[c for c in panel["clocks"] if lo<=c["start"]+1<=hi]
    snaps=[x for x in panel["samples"] if lo<=x["cycle"]<=hi]
    rows=[r for r in panel["rows"] if lo<=r["cycle"]<=hi]
    n=panel["config"]["population"]
    if not snaps or len(days)!=hi-lo+1 or len(rows)!=len(days):
        raise ValueError("Incomplete interval")
    def total(key):
        return sum(d["contacts"].get(key,0) for d in days)
    def mean(key):
        return float(np.mean([r[key] for r in rows]))
    chosen=len(days)*n
    arcs=sum(x["directed_arcs"] for x in snaps)
    old=chosen-total("filling")
    useful=total("positive_replaced")
    if (total("first_time")+total("return_visit")!=chosen or
            total("nominated")+total("random")!=chosen or
            useful!=total("positive_to_random")+total("positive_to_caller") or
            (lo>=101 and total("nominated")!=total("nominated_replaced")) or
            any(x["mutual_pairs"]*2+x["one_way"]!=x["directed_arcs"] for x in snaps)):
        raise ValueError("Unbalanced contact flow")
    return dict(first=lo,last=hi,chosen=chosen,replaced=old,
                first_time=total("first_time"),unique_per_person=total("first_time")/n,
                caller_share=ratio(total("nominated"),chosen),
                explored_share=ratio(total("random"),chosen),
                reply_to_previous=ratio(total("selected_by_prior_contact"),chosen),
                caller_wins_among_candidates=ratio(total("nominated"),total("callers_considered")),
                return_visit_share=ratio(total("return_visit"),chosen),
                useful_replaced=ratio(useful,old),
                useful_to_random_all=ratio(total("positive_to_random"),old),
                useful_given_random=ratio(total("positive_to_random"),old-total("nominated_replaced")),
                unilateral_snapshot_share=ratio(sum(x["one_way"] for x in snaps),arcs),
                unilateral_trades=ratio(sum(t["directed_trades"] for t in days),
                                        sum(t["accepted"] for t in days)),
                accepted_per_person_per_day=ratio(sum(t["accepted"] for t in days),chosen),
                expired_per_success=ratio(sum(t["stale"] for t in days),sum(t["accepted"] for t in days)),
                mean_living_vs_incoming=float(np.mean([x["in_vs_living"] for x in snaps])),
                max_incoming_at_samples=max(x["max_incoming"] for x in snaps),
                min_median_incoming_at_samples=min(x["p50_p95_p99_incoming"][0] for x in snaps),
                observers=len(snaps),
                indicators={k:mean(k) for k in (
                        "living_standard_mean","living_standard_median","living_standard_gini",
                        "living_standard_p10","living_standard_p90","fixed_basket_living_standard_median",
                        "rare_goods_exchange_media_share","value_weighted_rare_goods_monetary_share",
                        "aspiration_shortfall_share","friction_share_of_output_value","stock_value_gini",
                        "retailer_share","production_total","accepted_trade_volume","average_efficiency")})


def phases(long_run):
    if len(long_run["panels"])!=1 or long_run["days"]!=3000:
        raise ValueError("Need one completed long run")
    p=long_run["panels"][0]
    n=p["config"]["population"]
    if len(p["clocks"])!=3000 or not p["mode"]=="Both" or p["final"]["directed_arcs"]!=100*n:
        raise ValueError("Incorrect horizon or network")
    if [q["start"] for q in p["clocks"]]!=list(range(3000)):
        raise ValueError("Not a continuous market")
    if [q["cycle"] for q in p["rows"]]!=list(range(1,3001)):
        raise ValueError("Repeated summary")
    limits=contact_limits(n)
    phases=[interval(p,lo,hi) for lo,hi in (
        (1,100),(101,500),(501,1000),(1001,1500),(1501,2000),(2001,2500),(2501,3000))]
    summary=interval(p,101,3000)
    total=sum(x["first_time"] for x in phases)
    unique=p["final"]["unique_outgoing"]
    if abs(unique["mean"]*n-total)>.1 or unique["maximum"]>limits["outgoing_named_at_most"]:
        raise ValueError("Cumulative unique contacts do not match entries")
    if any(c["layout"]["mean_friends"]!=min(100,c["start"]) for c in p["clocks"]):
        raise ValueError("Not all active contact slots present")
    return dict(population=n,policy=p["mode"],seed=p["config"]["seed"],
                distinct_outgoing_pairs=total, compared_to_uniform=(total/n)/limits["random_only_expected_distinct"],
                period=summary,phases=phases,limits=limits, final=p["final"],
                retention=p["retention"], draws=p["economy"]["drawdowns"],
                checkpoints=p["archives"], restart=p["checks"],
                total=long_run["total_with_startup"], observed_hours=long_run["elapsed"]/3600)


def partitions(later, checkpoints):
    archives={x["sha256"]:x["day"] for x in checkpoints}
    comparisons={}
    events=[]
    for panel in later["panels"]:
        after=panel["following"]
        when=archives[panel["source"]]
        seed_day=panel["training"]["cycle"]
        if (when+1!=seed_day or not after or
                [x["cycle"] for x in after]!=list(range(seed_day+1,seed_day+1+len(after)))):
            raise ValueError("An observation overlaps the training window")
        events.extend(after)
        for part in panel["splits"]:
            tag=str(part["devices"])+"_"+part["mode"]
            if len(after)!=len(part["following"]):
                raise ValueError("Wrong number of held-out samples")
            for observation, traffic in zip(after,part["following"]):
                if (traffic["observed"]!=observation["trades"] or
                        not 0<=traffic["one_way_crossings"]<=observation["one_way"] or
                        not 0<=traffic["stale_crossings"]<=observation["stale"]):
                    raise ValueError("Invalid held-out count")
                comparisons.setdefault(tag,[]).append((traffic,observation,panel["population"]))
    splits={}
    for tag,group in comparisons.items():
        remote=sum(x["remote"] for x,_,_ in group)
        volume=sum(y["trades"] for _,y,_ in group)
        stale=sum(y["stale"] for _,y,_ in group)
        one=sum(y["one_way"] for _,y,_ in group)
        nonmutual=sum(x["one_way_crossings"] for x,_,_ in group)
        arrival=sum(x["active_with_remote"] for x,_,_ in group)
        splits[tag]=dict(n=len(group),remote=ratio(remote,volume),
                        min_max=np.percentile([x["remote_fraction"] for x,_,_ in group],[0,100]).tolist(),
                        initiators=ratio(arrival,sum(n for _,_,n in group)),
                        remote_stale=ratio(sum(x["stale_crossings"] for x,_,_ in group),stale),
                        remote_mutual=ratio(remote-nonmutual,volume-one),
                        remote_one_way=ratio(nonmutual,one),mean_posts=remote/len(group))
    sales=sum(x["trades"] for x in events)
    rare=sum(x["repetition"]["rare"] for x in events)
    frequent=sum(x["repetition"]["repeat10"] for x in events)
    concentrated=sum(x["repetition"]["repeat10_rare"] for x in events)
    def count(k):
        return sum(x["activity"][k] for x in events)
    contacts=dict(pairs_listed=count("pairs_listed"), both=count("both_initiated"),
            single=count("one_initiated"), neither=count("neither_initiated"),
            unilateral=count("unilateral_listed"), one_way_active=count("unilateral_initiated"),
            share_both=ratio(count("both_initiated"),count("pairs_listed")),
            share_mutual_any=ratio(count("both_initiated")+count("one_initiated"),count("pairs_listed")),
            share_one_way_any=ratio(count("unilateral_initiated"),count("unilateral_listed")),
            trades_dual=ratio(count("trades_on_two_initiator_pairs"),sales),
            mean_initiated=float(np.mean([x["activity"]["active_outgoing"] for x in events])),
            peak_incoming=max(x["activity"]["peak_incoming"] for x in events))
    displaced={}
    for source in ("explore","caller"):
        checks=[x["replaced"][source] for x in events]
        total=sum(v["total"] for v in checks)
        displaced[source]=dict(total=total,
                positive=ratio(sum(v["positive"] for v in checks),total),
                over_1pct=ratio(sum(v["fractions_over_1pct"] for v in checks),total),
                over_10pct=ratio(sum(v["fractions_over_10pct"] for v in checks),total),
                mean_fraction=ratio(sum((v["average_relative"] or 0.)*v["total"] for v in checks),total),
                maximum=max(v["max_relative"] for v in checks))
    return dict(splits=splits,days=[x["cycle"] for x in events], trades=sales, contacts=contacts,
                losses=sum(x["private_gain"]["losses"] for x in events), displaced=displaced,
                one_way=sum(x["one_way"] for x in events),
                repeated_10=frequent,rare=rare,
                among_sales=ratio(frequent,sales),
                among_rare=ratio(concentrated,rare),
                among_neither_rare=ratio(frequent-concentrated,sales-rare),
                most_repeated=max([x["repetition"]["largest"] for x in events],key=lambda x:x["repeats"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--long",type=Path,required=True)
    parser.add_argument("--cuts",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    deps={}
    study=phases(read(args.long,deps))
    traffic=partitions(read(args.cuts,deps),study["checkpoints"])
    summary=dict(scope=__doc__, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                 network=study,traffic=traffic,deps=deps,complete=True)
    _atomic_write_json(args.out,summary)
    print(study["population"],study["final"]["unique_outgoing"],traffic["trades"],
          {tag:round(item["remote"],3) for tag,item in traffic["splits"].items()})


if __name__=="__main__":
    main()
