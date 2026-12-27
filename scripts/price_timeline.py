"""Publish the dated, verified speed experiment. No model is run or policy chosen here."""
import argparse
import csv
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_view import embed
from scripts.price_scale_panel import load
from scripts.price_timed_resume import timing
from scripts.price_verified import (ENDPOINTS, FIELDS_TO_REPORT, drawdowns, journal_hashes,
                                    proof_trials, read, report_periods)

TARGET = 10.
GROUPS = (1,5,10,20,50,100)
FIELDS = ("cycle","known","step","report","write","total","proposed","trades","saved",
          *FIELDS_TO_REPORT,"production_time_value","tce_cost_in_time_total","spoilage_cost_in_time_total")


def time_groups(timings):
    """Times are complete per-cycle seconds. They exclude one-time verification work."""
    return dict(total=timing(timings),saved=timing([x for x in timings if x["saved"]]),
                plain=timing([x for x in timings if not x["saved"]]))


def workload(timings):
    """Stratify by realized work only for description, using complete networks."""
    if len(timings)<50 or any(x["known"]!=100 for x in timings):
        raise ValueError("A full network window is required")
    rank=np.argsort([x["proposed"] for x in timings],kind="stable")
    groups=[]
    for bucket in np.array_split(rank,5):
        periods=[timings[i] for i in bucket]
        n=len(periods)
        first,last=periods[0]["proposed"],periods[-1]["proposed"]
        average={k:sum(r[k] for r in periods)/n for k in ("proposed","trades","saved","step","total")}
        groups.append(dict(n=n,start=first,end=last,average=average,
                           excess=sum(s["total"]>TARGET for s in periods),
                           peak=max(s["total"] for s in periods)))
    if sum(g["n"] for g in groups)!=len(timings):
        raise ValueError("Incomplete load categories")
    return groups


def material_summary(audits,end):
    starts=[100,200]+[k for k in ENDPOINTS if k<=end]
    if [q["step"] for q in audits]!=[k+1 for k in starts]:
        raise ValueError("Missing or repeated audit")
    for r in audits:
        a,b=r["delivered"],r["balance"]
        if (r["timed"]!=(r["step"]<=end) or r["accepted"]>r["attempts"] or r["accepted"]<0
                or a["missing"]!=b["unmet_base"] or b["cells"]!=1_000_000 or b["people"]!=10_000
                or b["max_balance_share"]>1 or a["hidden_by_volume"]>a["missing"]
                or not 0<=b["under_with_time"]<=a["missing"]):
            raise ValueError("Unexpected audited material or period")
    return {k:sum(r[k] for r in audits) for k in ("attempts","accepted")}


def dated(payload,periods):
    if not payload or len(payload)!=len(periods):
        raise ValueError("Missing day")
    values=[]
    for i,(r,t) in enumerate(zip(payload,periods,strict=True),1):
        if (r["cycle"]!=i or t["cycle"]!=i or t["trades"]!=r["accepted_trade_count"]
                or t["proposed"]!=r["proposed_trade_count"] or t["saved"]!=(i%5==0)
                or t["trades"]>t["proposed"] or not 0<=t["known"]<=100
                or i>100 and t["known"]!=100
                or min(t[k] for k in ("step","report","write"))<0
                or abs(t["total"]-t["step"]-t["report"]-t["write"])>1.e-6
                or r["production_time_value"]<=0):
            raise ValueError("Unexpected work, date or quantities")
        row=[(t[k] if k in t else r[k]) for k in FIELDS]
        if not np.isfinite(row).all():
            raise ValueError("Incomplete metrics")
        values.append(row)
    return values


def source(root):
    current,payload,periods=load(root/"price_target_fast.json")
    end=current["periods"]
    if end not in ENDPOINTS:
        raise ValueError("Only a finished stage can be published")
    file=root/f"price_verified_{end}.json"
    record=read(file)
    sources=record["sources"]
    inputs={file.name:digest(file)}
    manifest=f"price_target_fast_{end}.json"
    if (record["script"]!=digest(Path(__file__).with_name("price_verified.py"))
            or record["last"]!=end or digest(root/"price_target_fast.json")!=sources[manifest]
            or record["native"]!=current["native"] or current["workers"]!=8 or current["priority"]!=64
            or record["steps"]!=timing(periods) or record["full"]!=timing(periods[100:])
            or record["over_goal"]!=[x["cycle"] for x in periods if x["total"]>TARGET]
            or record["stages"]!=report_periods(payload,periods) or record["economy"]!=drawdowns(payload)
            or any(Path(k).name!=k or digest(root/k)!=h for k,h in sources.items())):
        raise ValueError("The verified history changed")
    folder=Path(current["directory"])
    history=journal_hashes(folder,end)
    proofs=proof_trials([(k,root/f"price_target_material_{k}.json")for k in history],current,folder,
                        payload,{k:sources[f"price_target_fast_{k}.json"]for k in history})
    if record["audits"]!=proofs:
        raise ValueError("Changed material checks")
    inputs.update(sources)
    inputs.update({f.name:digest(f) for f in (Path(__file__),Path(__file__).with_name("price_timeline.html"))})
    panel=dict(last=end,groups=list(GROUPS),health=current["health"],inputs=inputs,
               fields=list(FIELDS),values=dated(payload,periods),stages=record["stages"],core=record["steps"],
               full=time_groups(periods[100:]),bins=workload(periods[100:]),over=record["over_goal"],
               audits=proofs,audited=material_summary(proofs,end),later=record["extended"],
               economy=record["economy"],segments=record["segments"],sensitivity=record["sensitivity"])
    return panel


def publish(root):
    data=source(root)
    template=Path(__file__).with_name("price_timeline.html")
    prefix=root/f'price_timeline_{data["last"]}'
    table=prefix.with_suffix(".csv")
    with table.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(data["fields"])
        writer.writerows(data["values"])
    data["csv"]=table.name
    data["proof"]=prefix.with_suffix(".json").name
    view=prefix.with_suffix(".html")
    view.write_text(embed(template.read_text(encoding="utf-8"),data),encoding="utf-8",newline="\n")
    output={k:v for k,v in data.items() if k not in ("fields","values","sensitivity","economy")}
    output.update(table_hash=digest(table),page_hash=digest(view))
    _atomic_write_json(prefix.with_suffix(".json"),output)
    print(view,data["audited"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("experiment_results"))
    args=parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        publish(args.results)
