"""Translate device work and independent address choices to population scenarios.

Strictly offline: do not feed a global result or a network rank into a turn.
GB is decimal. Memory is an allocation model, not an available-VRAM reading.
Time is a conditional projection, not a 3,000-day observation.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import math

import numpy as np

from emergent_money.long_run import _atomic_write_json


POPULATIONS = (10_000,20_000,50_000,100_000,1_000_000)
PERIODS = 3000
K = 100
GOODS = 100


def projected(n, pages, *, half=False, width=512):
    """Bytes for the Both dated bank including its regular daily report.

    Persistent arrays + peak slot reservation + ordinary temporary rows.
    Does not count CUDA context/compiler, restore scratch, allocator cache
    or caller-retention variant. Calibrate against measured used bytes.
    """
    if n<=K or not 1<=pages<=13 or not 1<=width<=4096:
        raise ValueError("Unsupported dimensions")
    personal = n*GOODS*(32*4+9*8+8+4+8+4)
    contacts = n*K*(3*4+8+12)
    work = n*(7*4+5*4+2*4+13*8+GOODS*8+2*3*4+4+4+6*8)
    readout = math.ceil(n/128)*22*GOODS*8
    dating = n*(GOODS*16+K*8+4+4+(129 if half else 33)*4)
    index = n*K*(28+14*4)
    pool = n*K*pages*(68+(8 if half else 16))
    scratch = (width*((9*GOODS+K*(1+8*GOODS))*4 + 2*(K+1)*GOODS*8 + K*GOODS*4 + 116)
               + min(n,512)*K*GOODS*8 + 4000)
    # Reproduce the actual preflight in Day.__init__ for this case
    # (thin host, no opening quote cube, Both, no receipt trace).
    est = (index+pool+min(n,512)*K*GOODS*8 + n*K*32 +
           n*GOODS*(32*4+9*8+45+16) + n*(8*K+140+(384 if half else 0)) +
           width*((9*GOODS+K*(1+8*GOODS))*4 + 2*(K+1)*GOODS*8 + K*GOODS*4) +
           10_000_000)
    return dict(personal=personal, contacts=contacts, work=work, readout=readout,
                preflight_min_free=math.ceil(1.1*est+500_000_000),
                dating=dating, index=index, pool=pool, scratch=scratch,
                total=personal+contacts+work+readout+dating+index+pool+scratch)


def contact_limits(n, periods=PERIODS):
    """At most one new outgoing slot a day, none on day zero.

    With every draw uniform, the first K addresses are distinct. An unseen
    given individual then has probability 1/(N-1-K) of being drawn each day.
    Conditional selection of an incoming customer changes this null model.
    The upper bound on distinct selected contacts does not bound visitors.
    """
    if n<=K+2 or periods<1:
        raise ValueError("Need a wider population and a positive horizon")
    others = n-1
    rounds = max(0,periods-K)
    distinct = min(K,periods)+(others-K)*(-math.expm1(rounds*math.log1p(-1/(others-K))))
    return dict(full_addresses=n*K, mean_incoming=K, max_incoming=others,
                uniform_reciprocal_fraction=K/others,
                uniform_shared=K*K*(n-2)/(others*others),
                outgoing_named_at_most=min(others,periods), outgoing_used_at_most=min(others,periods-1),
                selected_share_limit=min(periods/others,1.), random_only_expected_distinct=distinct,
                random_only_share=distinct/others, inbound_callers_can_exceed_k=True)


def daily(p, start, end):
    times = [c for c in p["clocks"] if start<=c["start"]+1<=end]
    rows = [r for r in p["rows"] if start<=r["cycle"]<=end]
    if len(times)!=end-start+1 or len(rows)!=len(times):
        raise ValueError("Incomplete real time interval")
    t = np.array([q["wall"]-q["save"] for q in times])
    working = np.array([q["device"] for q in times])
    return dict(begin=start, end=end, count=len(times),
                day_without_disk=float(t.mean()), device=float(working.mean()),
                p10_p50_p90=np.quantile(t,[.1,.5,.9]).tolist(),
                mean_accepted=float(np.mean([c["accepted"] for c in times])),
                mean_stale=float(np.mean([c["stale"] for c in times])),
                one_way_fraction=sum(c["directed_trades"] for c in times)/max(1,sum(c["accepted"] for c in times)),
                mean_agents_per_group=float(np.mean([c["layout"]["mean"] for c in times])),
                mean_degree_timing=float(np.mean([c["layout"]["degree_vs_order"] for c in times])),
                means={k:float(np.mean([b[k] for b in rows])) for k in
                       ("living_standard_mean","living_standard_median","living_standard_gini",
                        "retailer_share","rare_goods_exchange_media_share","friction_share_of_output_value")})


def read(source, deps):
    raw = Path(source).read_bytes()
    obj = json.loads(raw)
    if not obj.get("complete",False):
        raise ValueError("Use a complete series: "+str(source))
    deps[str(source)] = sha256(raw).hexdigest()
    return obj


def checkpoint_cost(p):
    t = [q["save"] for q in p["clocks"] if q["save"]>0]
    archives = p["archives"] if "archives" in p else [p["archive"]]
    if not t or len(t)!=len(archives) or len(p["checks"])!=1:
        raise ValueError("Expected matching fresh run saves and one restore")
    if [q["start"]+1 for q in p["clocks"] if q["save"]>0]!=[a["day"] for a in archives]:
        raise ValueError("Save day mismatch")
    check = p["checks"][0]
    return dict(bytes=float(np.mean([a["bytes"]+a["meta"] for a in archives])),
                write=float(np.mean(t)), restore=check["restore"], count=len(t),
                day=check.get("cycle",check.get("day")))


def economics(p, pages, half):
    n = p["config"]["population"]
    c = p["config"]
    if (not c["goods"]==c["acquaintances"]==c["active_acquaintances"]==100 or
            len(p["clocks"])<211 or p["final"]["directed_arcs"]!=100*n or
            p.get("mode","Both")!="Both"):
        raise ValueError("Incompatible panel")
    allocation = projected(n,pages,half=half,width=p["width"])["total"]
    if abs(allocation-p["allocation"])>128_000:
        raise ValueError((n,"unmatched storage",allocation,p["allocation"]))
    if not any(s["cycle"]==100 and s["directed_arcs"]==100*n for s in p["samples"]):
        raise ValueError("Address list did not fill as expected")
    after = daily(p,101,210)
    price = checkpoint_cost(p)
    initial = daily(p,1,100)
    samples = [s for s in p["samples"] if 101<=s["cycle"]<=210]
    if len(p["clocks"])!=len(p["rows"]) or any(
            t["start"]!=i or r["cycle"]!=i+1 or t["layout"]["mean_friends"]!=min(K,i)
            for i,(t,r) in enumerate(zip(p["clocks"],p["rows"]))):
        raise ValueError("Non-contiguous days or missing contacts")
    # Only the end-of-day choice releases pages. Each owner can
    # remove at most one address of at most ceil(200/16) pages.
    top=max((t["page_count"]+(n*13 if t["start"]>=K else 0)) for t in p["clocks"])
    return dict(population=n, pages=pages, half=half, architecture_bytes=allocation,
                peak_including_pending_release_upper_bound=min(pages,top/(K*n)),
                measured_bytes=p["allocation"], host_mirror_bytes=p["host"],
                spare=p["min_free"], peak_pages=p["peak_pages"], startup=p["startup"],
                first=initial, filled=after, intervals=[daily(p,i,i+9) for i in range(101,211,10)],
                sample_count=len(samples), final=p["final"],
                sample_mean_new_caller_share=float(np.mean([s["posted"][3]/n for s in samples])),
                checkpoint=price)


def project(row, n, save_period):
    if save_period<=0 or PERIODS%save_period:
        raise ValueError("Supply a checkpoint divisor of 3000")
    base = row["population"]
    factor = n/base
    first = row["first"]["day_without_disk"]*factor
    main = row["filled"]["day_without_disk"]*factor
    save = row["checkpoint"]["write"]*factor
    days = PERIODS-100
    wall = (100*first+days*main+save*(PERIODS//save_period))
    d = row["filled"]["device"]*factor
    gpu = 100*row["first"]["device"]*factor+days*d
    return dict(source_population=base, time_multiplier=factor, device=d, main_without_save=main,
                seconds_per_day=wall/PERIODS, hours=wall/3600.,
                checkpoint_bytes=row["checkpoint"]["bytes"]*factor,
                writes_tb=row["checkpoint"]["bytes"]*factor*(PERIODS//save_period)/1e12,
                device_only_speedup_hours={str(x):(wall-gpu+gpu/x)/3600 for x in (1,1.5,2,2.5,4)},
                speedup_for_10s=wall/PERIODS/10, speedup_for_3h=wall/10800,
                throughput_3h=n*PERIODS/10800,
                perfect_parallel_equivalents_3h=math.ceil(wall/10800))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--files",type=Path,nargs="+",required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    deps = {}
    recent = {}
    for path in args.files:
        d=read(path,deps)
        for p in d["panels"]:
            n=p["config"]["population"]
            if n in recent:
                raise ValueError("Supply one fresh trial per size")
            recent[n] = economics(p,d["pages"],d.get("half",False))
    if max(recent)!=100_000:
        raise ValueError("100k anchor required")
    short = read("experiment_results/parallel_g53sparse.json",deps)
    case = {}
    for n in POPULATIONS:
        s = 143258*n+5600
        out = dict(network=contact_limits(n), dense=s,
                   memory={tag:{str(k):projected(n,k,half=half) for k in (4,5,6,7,8,13)}
                           for tag,half in (("normal",False),("half",True))},
                   host=23258*n+5600, max_contact_days=n*K*PERIODS,
                   eligible_contact_days=n*(K*(K-1)//2+K*(PERIODS-K)))
        if n in recent or n>100_000:
            row = recent[min(n,100_000)]
            out["projected"] = {str(dt):project(row,n,dt) for dt in (5,25,100,250,500)}
        case[str(n)]=out
    for p in short["panels"]:
        n=p["population"]
        case[str(n)]["lifted_25_hours"] = p["means"]["wall"]*PERIODS/3600
    # Replacing 101..210 by all full-book days is a sensitivity
    # check, not a prediction that the larger populations behave alike.
    for path in args.files:
        d=read(path,deps)
        for p in d["panels"]:
            if len(p["clocks"])!=PERIODS:
                continue
            n=p["config"]["population"]
            early=recent[n]["filled"]["day_without_disk"]
            observed=daily(p,101,PERIODS)
            ratio=observed["day_without_disk"]/early
            day_stages=[daily(p,i,min(i+99,PERIODS)) for i in range(1,PERIODS+1,100)]
            case[str(n)]["observation"]=dict(
                total=d["elapsed"], total_with_startup=d["total_with_startup"], full_days=observed,
                timing_hours=sum(q["wall"] for q in p["clocks"])/3600,
                audit=sum(q["observation"] for q in p["clocks"]),
                days=PERIODS, prices="retail", stages=day_stages,
                later_vs_early=ratio, checkpoint_interval=d["save"])
            for other in case.values():
                for q in other.get("projected",{}).values():
                    delta=(PERIODS-100)*q["main_without_save"]*(ratio-1)/3600.
                    q["using_full_days_ratio_from_"+str(n)+"_hours"] = q["hours"]+delta
    data = dict(scope=__doc__, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                periods=PERIODS, deps=deps, runs=recent, scenarios=case, complete=True)
    _atomic_write_json(args.out,data)
    print([(n,round(q["projected"]["25"]["hours"],3)) for n,q in case.items() if "projected" in q])


if __name__=="__main__":
    main()
