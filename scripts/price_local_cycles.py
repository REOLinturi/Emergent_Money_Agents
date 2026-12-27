"""Identify local reversals as distinct from the original high-water drawdowns."""
import argparse
import csv
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_verified import read, FIELDS_TO_REPORT

METRICS = ("living_standard_median","living_standard_mean","production_total")
MONEY = ("rare_goods_monetary_share","value_weighted_rare_goods_monetary_share",
         "rare_goods_exchange_media_share")
FOLLOW = ("living_standard_gini","stock_value_gini","fixed_basket_living_standard_median",
          "accepted_trade_count","accepted_trade_volume","average_efficiency","tce","spoilage",*MONEY)


def reversals(values, loss):
    """Alternate descent of loss and reciprocal climb. No later event reuses the same slope."""
    if (len(values)<2 or not (0<loss<1) or not np.isfinite(values).all() or np.min(values)<=0):
        raise ValueError("Invalid reversal input")
    peak = 0
    low = None
    for i,x in enumerate(values):
        if low is None:
            if x>values[peak]:
                peak = i
            elif x<=(1-loss)*values[peak]:
                low = first = i
        elif x<values[low]:
            low = i
        elif x*(1-loss)>=values[low]:
            yield peak,first,low,i
            peak,low = i,None
    if low is not None:
        yield peak,first,low,None


def periodize(data, width, offset, skip=100):
    if width<=0 or not 0<=offset<width or skip<0:
        raise ValueError("Invalid window")
    start = skip+offset
    n = (len(data["cycle"])-start)//width
    if n<2:
        raise ValueError("Incomplete history")
    def grouped(k):
        x = data[k][start:start+width*n].reshape(n,width)
        if not np.isfinite(x).all():
            raise ValueError("Incomplete data")
        return x
    grouped_values = {k:grouped(k).mean(axis=1) for k in FIELDS_TO_REPORT}
    unit = grouped("production_time_value").sum(axis=1)
    if np.any(unit<=0):
        raise ValueError("Missing production value")
    for k in ("tce","spoilage"):
        grouped_values[k] = grouped(k+"_cost_in_time_total").sum(axis=1)/unit
    return dict(last=grouped("cycle")[:,-1], **grouped_values)


def episodes(grid, metric, loss, detail):
    values = grid[metric]
    indices = list(reversals(values,loss))
    completed = [(h,t) for h,_,t,r in indices if r is not None]
    stats = dict(count=len(indices),confirmed=len(completed))
    for k in FOLLOW:
        change = [float(grid[k][t]-grid[k][h]) for h,t in completed]
        stats[k] = dict(higher=sum(v>0 for v in change),lower=sum(v<0 for v in change),
                        median=float(np.median(change)) if change else None)
    if detail:
        def point(i):
            if i is None:
                return None
            return {k:int(x[i]) if k=="last" else float(x[i]) for k,x in grid.items()}
        events = []
        for j,(peak,down,bottom,confirmed) in enumerate(indices):
            end = indices[j+1][0] if j+1<len(indices) else len(values)-1
            if end<=bottom:
                end = bottom
            local = next((i for i in range(bottom+1,end+1) if values[i]>=values[peak]),None)
            events.append(dict(peak=point(peak),crossing=point(down),bottom=point(bottom),
                               rebound=point(confirmed),recovered_before_next=point(local),
                               strongest=point(bottom+int(np.argmax(values[bottom:end+1]))),
                               loss=float(1-values[bottom]/values[peak])))
        stats.update(events=events)
    return stats


def evaluate(data):
    center = {}
    alternatives = []
    for width in (5,10,20):
        for offset in range(width):
            grouped = periodize(data,width,offset)
            for cutoff in (.1,.2,.3):
                main = (width,offset,cutoff)==(10,0,.2)
                for k in METRICS:
                    result = episodes(grouped,k,cutoff,main)
                    if main:
                        center[k] = result
                    else:
                        alternatives.append(dict(width=width,offset=offset,loss=cutoff,metric=k,**result))
    return center, alternatives


def inputs(root):
    name = root/"price_timeline_3000.json"
    d = read(name)
    stamp = root/"price_verified_3000.json"
    table = name.with_suffix(".csv")
    if (d["last"]!=3000 or d["table_hash"]!=digest(table) or d["inputs"][stamp.name]!=digest(stamp)
            or d["inputs"]["price_timeline.py"]!=digest(Path(__file__).with_name("price_timeline.py"))):
        raise ValueError("Mismatched economic timeline")
    with table.open(encoding="utf-8",newline="") as stream:
        r = list(csv.DictReader(stream))
    data = {k:np.asarray([float(x[k]) for x in r]) for k in (*FIELDS_TO_REPORT,"cycle","known",
            "production_time_value","tce_cost_in_time_total","spoilage_cost_in_time_total")}
    if not np.array_equal(data["cycle"],np.arange(1,3001)) or not np.all(data["known"][100:]==100):
        raise ValueError("Noncontiguous or limited partner sample")
    return data,{p.name:digest(p) for p in (name,stamp,table,Path(__file__))}


def run(root):
    data, hashes = inputs(root)
    series, checks = evaluate(data)
    table = root/"price_local_cycles.csv"
    cells = []
    for metric, group in series.items():
        for i,event in enumerate(group["events"],1):
            row = dict(metric=metric,event=i,loss=event["loss"])
            for phase in ("peak","crossing","bottom","rebound","recovered_before_next","strongest"):
                point = event[phase]
                row[phase] = None if point is None else point["last"]
                for key in (*METRICS,*FOLLOW):
                    row[f"{phase}_{key}"] = None if point is None else point[key]
            cells.append(row)
    if not cells or len(checks)!=312:
        raise ValueError("Insufficient histories")
    with table.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(cells[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(cells)
    _atomic_write_json(table.with_suffix(".json"),dict(cutoff=.2,skip=100,width=10,offset=0,inputs=hashes,
                       primary=series,checks=checks,csv=digest(table)))
    print("Confirmed", [(k,v["confirmed"]) for k,v in series.items()])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(opt.results)
