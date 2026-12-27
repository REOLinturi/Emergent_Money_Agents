"""Join the uninterrupted economic record and the timed segments, not the intervals between them."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import FIELDS
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import scaled_config
from scripts.price_breadth import episodes
from scripts.price_scale_panel import load, summary
from scripts.price_timed_resume import account, timing, validate

ENDPOINTS = (250,500,1000,2000,3000)
FIELDS_TO_REPORT = ("living_standard_mean","living_standard_median","living_standard_p10",
                    "living_standard_p90","living_standard_gini","living_standard_top_decile_share",
                    "fixed_basket_living_standard_median","aspiration_shortfall_share",
                    "stock_value_gini","average_efficiency","production_total","stock_total",
                    "accepted_trade_count","accepted_trade_volume","rare_goods_monetary_share",
                    "value_weighted_rare_goods_monetary_share","rare_goods_exchange_media_share")


def read(path):
    return json.loads(path.read_bytes())


def check_copy(path, report):
    for suffix,label in (("npz","state"),("json","meta")):
        if digest(path/f"checkpoint_latest.{suffix}")!=report[f"{label}_sha256"]:
            raise ValueError(f"{path}: different {label}")


def preserve(folder, report):
    """Only copy a verified endpoint absent from the original keep schedule. No replacements."""
    k = report["periods"]
    if k not in ENDPOINTS or k in report["keep"] or folder.resolve()!=Path(report["directory"]).resolve():
        raise ValueError("Not an unscheduled archive point")
    check_copy(folder,report)
    dest = folder/f"state_{k}"
    dest.mkdir(exist_ok=False)
    for suffix in ("json","npz"):
        file = f"checkpoint_latest.{suffix}"
        with (folder/file).open("rb") as src, (dest/file).open("xb") as dst:
            shutil.copyfileobj(src,dst,length=4*1024*1024)
    check_copy(dest,report)


def journal_hashes(folder, count):
    outputs = {}
    for key, file in (("metrics","metrics.jsonl"),("times","timings.jsonl")):
        rows = (folder/file).read_bytes().splitlines(keepends=True)
        if len(rows)!=count or not all(q.endswith(b"\n") for q in rows):
            raise ValueError("Incomplete journal")
        h = hashlib.sha256()
        for i, line in enumerate(rows,1):
            h.update(line)
            if i in ENDPOINTS:
                outputs.setdefault(i,{})[key+"_sha256"] = h.hexdigest()
    return outputs


def verify_segment(old, new, receipt):
    for key, value in account(old,new,receipt["elapsed"]).items():
        if receipt[key]!=value:
            raise ValueError(f"Different time or proposals in {key}")
    start, stop = (datetime.fromisoformat(receipt[k]) for k in ("begin","end"))
    if (start.tzinfo is None or stop.tzinfo is None or stop<start or receipt["binary"]!=new["native"]
            or receipt["cycle_scope"]!=new["scope"]):
        raise ValueError("Incorrect clock or measurement boundary")
    return dict(first=receipt["first"],last=receipt["last"],n=receipt["total"]["n"],
                seconds=receipt["elapsed"],inside=receipt["measured"],outside=receipt["outside_cycles"],
                average=receipt["elapsed_per_cycle"],over_10=receipt["total"]["over_10"])


def drawdowns(rows, width=10, offset=0):
    """Non-overlapping windows after the first 100; no inference about the same people."""
    if width<1 or not 0<=offset<width:
        raise ValueError("Invalid width")
    skip = 100+offset
    n = (len(rows)-skip)//width
    if n<2:
        raise ValueError("Not enough complete mature intervals")
    def blocks(key):
        a = np.array([r[key] for r in rows[skip:skip+width*n]],float)
        if not np.isfinite(a).all():
            raise ValueError("Incomplete economy")
        return a.reshape(n,width).mean(axis=1)
    values = {k:blocks(k) for k in FIELDS_TO_REPORT}
    qty = blocks("production_time_value")
    values["tce"]=blocks("tce_cost_in_time_total")/qty
    values["spoilage"]=blocks("spoilage_cost_in_time_total")/qty
    def point(i):
        if i is None:
            return None
        return dict(first=skip+1+i*width,last=skip+(i+1)*width,
                    **{k:float(v[i]) for k,v in values.items()})
    result = {}
    for key in ("living_standard_mean","living_standard_median","production_total"):
        x = values[key]
        losses = []
        for peak,trough,recovery in episodes(x):
            fraction = float(1-x[trough]/x[peak])
            if fraction+1.e-12<.05:
                continue
            losses.append(dict(drop=fraction,peak=point(peak),low=point(trough),back=point(recovery)))
        stats = {}
        for pct in (5,10,20):
            relevant = [x for x in losses if x["drop"]+1.e-12>=pct/100]
            stats[str(pct)] = dict(count=len(relevant),recovered=sum(v["back"] is not None for v in relevant))
        result[key] = dict(counts=stats,events=losses,
                           worst=max(losses,key=lambda v:v["drop"]) if losses else None)
    return dict(width=width,offset=offset,blocks=n,first=point(0),last=point(n-1),series=result)


def report_periods(payload, times):
    if (not payload or len(payload)!=len(times) or any(t["known"]!=100 for t in times[100:])
            or any(t["saved"]!=(i%5==0) for i,t in enumerate(times,1))):
        raise ValueError("Unavailable contacts or inconsistent saves")
    sections = []
    cuts = [n for n in (0,100,*ENDPOINTS) if n<=len(payload)]
    if cuts[-1]!=len(payload):
        raise ValueError("Nonstandard endpoint")
    for start, stop in zip(cuts,cuts[1:]):
        w = times[start:stop]
        metrics = payload[start:stop]
        section = summary(metrics,w,10.)
        section.update(excess=timing(w)["over_10"],proposals=sum(r["proposed"] for r in w),
                       accepted=sum(r["trades"] for r in w),schedule=timing([r for r in w if r["saved"]]),
                       normal=timing([r for r in w if not r["saved"]]))
        section["metrics"] = {k:sum(r[k] for r in metrics)/len(metrics) for k in FIELDS_TO_REPORT}
        sections.append(section)
    return sections


def proof_trials(trials, manifest, folder, logs, hashes):
    records = {}
    for stop,path in trials:
        report = read(path)
        if (report["source"]!=hashes[stop] or report["fields"]!=list(FIELDS)
                or report["native"]!=manifest["native"] or report["workers"]!=8 or report["priority"]!=64):
            raise ValueError("Invalid trace provenance")
        for p in report["panels"]:
            k = p["start"]
            src = folder/f"state_{k}"
            if (k in records or not 0<k<=stop or src.resolve()!=Path(p["path"]).resolve()
                    or p["source_sha256"]!=digest(src/"checkpoint_latest.npz") or len(p["cycles"])!=1
                    or p["previous_report"]!=(k<stop)):
                raise ValueError("Repeated, altered or misdated replay")
            row = p["cycles"][0]
            if (not row["match"] or not row["live"] or row["cycle"]!=k+1
                    or (row["arrays"],row["metrics"],row["counters"])!=(71,78,9)
                    or p["report"]["cycle"]!=k+1 or row["attempts"]!=p["report"]["proposed_trade_count"]
                    or row["accepted"]!=p["report"]["accepted_trade_count"]
                    or k<len(logs) and p["report"]!=logs[k]):
                raise ValueError("Attempt count or outcome mismatch")
            records[k] = dict(step=k+1,timed=k<len(logs),attempts=row["attempts"],
                              accepted=row["accepted"],trace=row["trace_sha256"],**p["outcomes"])
    if set(records)!={100,200,*hashes}:
        raise ValueError("Missing selected checkpoints")
    return [records[k] for k in sorted(records)]


def run(results, copy_end):
    if priority()!=64:
        raise ValueError("Use Idle priority")
    name = "price_target_fast"
    current,payload,times = load(results/f"{name}.json")
    end = current["periods"]
    if end not in ENDPOINTS:
        raise ValueError("The continuation is still running or outside the design")
    folder = Path(current["directory"])
    validate(current,scaled_config(2039,"retail",10000,100,100),end,digest(native_binary_path()))
    if copy_end:
        preserve(folder,current)
        return
    config = scaled_config(2039,"retail",10000,100,100)
    hashes, sources, segments = {},{},[]
    prev = None
    history = journal_hashes(folder,end)
    traces = []
    for k,journal in history.items():
        path = results/f"{name}_{k}.json"
        panel = results/f"{name}_{k}_panel.json"
        report = read(path)
        validate(report,config,k,current["native"])
        check_copy(folder/f"state_{k}",report)
        source = digest(path)
        hashes[k] = source
        if prev is not None:
            word = prev["periods"]
            receipt = results/f"price_wait_{word}_{k}.json"
            check = read(receipt)
            if (check["before"]!=hashes[word] or check["after"]!=source):
                raise ValueError("Timer receipt is for different files")
            segments.append(verify_segment(prev,report,check))
            sources[receipt.name] = digest(receipt)
        compared = read(panel)
        c = compared["comparison"]
        if (report["samples"]!=times[:k] or any(report[key]!=v for key,v in journal.items())
                or report["health"]["nonfinite_fields"] or report["health"]["minimum_stock"]<0.
                or report["health"]["retailer_negative_margin_count"] or report["arrays_reloaded"]!=71
                or compared["trial"]!=source or compared["times"]["total"]!=summary(payload[:k],times[:k],10.)
                or c["periods"]!=50 or not c["equal"] or c["fields"]!=78 or len(c["states"])!=6
                or any(not v["equal"] or v["arrays"]!=71 for v in c["states"].values())):
            raise ValueError("Prefix not reproduced")
        sources[path.name] = source
        sources[panel.name] = digest(panel)
        trace = results/f"price_target_material_{k}.json"
        traces.append((k,trace))
        sources[trace.name] = digest(trace)
        prev = report
    if current!=prev:
        raise ValueError("Last sample differs from working history")
    proofs = proof_trials(traces,current,folder,payload,hashes)
    if segments:
        measured = sum(s["seconds"] for s in segments)
        n = sum(s["n"] for s in segments)
        extension = dict(n=n,first=251,last=end,seconds=measured,per_period=measured/n,
                         outside=sum(s["outside"] for s in segments))
    else:
        extension = None
    primary = drawdowns(payload)
    sensitivity = []
    for width in (5,10,20):
        for offset in range(width):
            trial = drawdowns(payload,width,offset)
            sensitivity.append(dict(width=width,offset=offset,
                                    counts={k:x["counts"] for k,x in trial["series"].items()}))
    result = dict(last=end,sources=sources,native=current["native"],scope=current["scope"],
                  steps=timing(times), full=timing(times[100:]),extended=extension,segments=segments,
                  stages=report_periods(payload,times),audits=proofs,
                  over_goal=[s["cycle"] for s in times if s["total"]>10],
                  economy=primary,sensitivity=sensitivity,script=digest(Path(__file__)))
    _atomic_write_json(results/f"price_verified_{end}.json",result)
    print(end, result["steps"],extension,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--archive-terminal",action="store_true",help="Copy the unscheduled final state, then exit")
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.results,args.archive_terminal)
