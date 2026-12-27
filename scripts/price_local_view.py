"""Build the offline payments view. Uses the completed analysis, no simulation code is invoked."""
import argparse
import csv
from math import isclose, isfinite
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_view import embed
from scripts.price_verified import read
from scripts.price_local_money import BANDS, KEY, NO_FRICTION, SCORES

DISPLAY = ("pay","pay_value","pay_both","active","chosen_retail","pay_retail","direct",
           "base_paid","base_received","base_loss","base_pay_loss",*SCORES,NO_FRICTION)
RATES = ("both","multi_peer","multi_good","spend_prior","spend_low","spend_high","friction","merchant")
TABLES = tuple("price_local_money_"+k+".csv" for k in ("blocks","events","goods"))
NAMES = ("peak","bottom","rebound")
WORK = Path(__file__).parent


def narrow(mapping, keys):
    result = {k:float(mapping[k]) for k in keys}
    if not all(isfinite(x) and x>=0 for x in result.values()):
        raise ValueError("Invalid daily intensity")
    return result


def pack(block):
    day = int(block["last"])
    header = narrow(block,("ls","gini","effective","top_share"))
    if (day<110 or day>3000 or day%10 or int(block["first"])!=day-9 or
            not 0<=int(block["top"])<100 or header["top_share"]>1 or header["effective"]>100.00001):
        raise ValueError("Bad date or catalogue")
    bands = {}
    for band in BANDS:
        picked = {}
        for label,fields in (("totals",DISPLAY),("shares",DISPLAY),("rates",RATES)):
            chosen = {}
            for k in fields:
                v = block[f"{band}_{label}_{k}"]
                if v=="" and label=="rates":
                    chosen[k] = None
                else:
                    value = float(v)
                    if not isfinite(value) or value<0 or (label!="totals" and value>1.00000001):
                        raise ValueError("Invalid fraction or total")
                    chosen[k] = value
            picked[label] = chosen
        bands[band] = picked
    for field in DISPLAY:
        a,b = (bands[k]["shares"][field] for k in ("rare","common"))
        if not isclose(a+b,1.,abs_tol=1.e-10) or not (
            bands["g0"]["shares"][field] <= bands["first4"]["shares"][field]+1.e-12 <= a+2.e-12):
            raise ValueError(f"{field} bands overlap")
    return dict(last=day,top=int(block["top"]),bands=bands,**header)


def check_windows(items, phases, events, summary):
    if (len(items)!=290 or [v["last"] for v in items]!=list(range(110,3001,10))
            or len(events)!=16):
        raise ValueError("Partial time series")
    points = {v["last"]:v for v in items}
    found, periods = set(), []
    for e in events:
        h,b,r = [int(e[k]["last"]) for k in NAMES]
        if not h<b<r or (periods and h<periods[-1][-1]):
            raise ValueError("Inconsistent event dates")
        periods.append([h,b,r])
        for k,last in zip(NAMES,(h,b,r),strict=True):
            found.add(str(last))
            record = points[last]
            if record["ls"]!=e[k][KEY] or record["gini"]!=e[k]["living_standard_gini"]:
                raise ValueError("Economic state differs")
            for tag,group in record["bands"].items():
                for kind,values in group.items():
                    if any(phases[str(last)][tag][kind][field]!=v for field,v in values.items()):
                        raise ValueError("Economic figures disagree")
    if found!=set(phases):
        raise ValueError("Unmatched phases")
    for field in DISPLAY:
        for name,i,j in (("peak_bottom",0,1),("bottom_rebound",1,2),("peak_rebound",0,2)):
            for kind,key in (("shares","share"),("totals","rare")):
                def get(last):
                    return points[last]["bands"]["rare"][kind][field]
                deltas = [get(x[j])-get(x[i]) for x in periods]
                group = summary[name][field][key]
                if (group["n"]!=16 or group["up"]!=sum(x>0 for x in deltas)
                        or group["down"]!=sum(x<0 for x in deltas)):
                    raise ValueError(f"Different count: {field} {name} {kind}")
    return periods


def value_effects(root, periods, day):
    path = root/"price_payment_factors.json"
    d = read(path)
    if (d["source"]!=digest(root/"price_local_money.json") or d["csv"]!=digest(path.with_suffix(".csv"))
            or d["method"]!=digest(WORK/"price_payment_factors.py")):
        raise ValueError("Unverified attribution")
    with path.with_suffix(".csv").open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    terms = ("count","mix","batch","valuation")
    result = []
    if len(rows)!=3*len(periods):
        raise ValueError("Missing contrast")
    for pos,(first,last,_) in enumerate(periods):
        row = rows[pos]
        if (row["start"]!="peak" or row["end"]!="bottom" or
                (int(row["number"]),int(row["first"]),int(row["last"]))!=(pos+1,first,last)):
            raise ValueError("Wrong attribution dates")
        vals = {group:[float(row[f"{group}_{term}"]) for term in terms] for group in ("rare","common")}
        a,b = (day[k//10-11]["bands"]["rare"]["shares"]["pay_value"] for k in (first,last))
        delta = sum(map(sum,vals.values()))
        if (not isclose(delta,b-a,abs_tol=1.e-12) or not isclose(b,float(row["new"]),abs_tol=1.e-12)
                or not isclose(a,float(row["old"]),abs_tol=1.e-12)):
            raise ValueError("Wrong attribution total")
        result.append(dict(old=a,new=b,**vals))
    return result,digest(path)


def source(root):
    name = root/"price_local_money.json"
    d = read(name)
    turns = root/"price_local_cycles.json"
    stamp = root/"price_verified_3000.json"
    receipt = root/"price_local_receipts"/"complete.json"
    tpl = WORK/"price_local_view.html"
    record = read(turns)
    if (set(d["tables"])!=set(TABLES) or d["inputs"]!=dict(receipts=digest(receipt),
            source=digest(stamp),events=digest(turns),script=digest(WORK/"price_local_money.py"))
            or record["inputs"]["price_verified_3000.json"]!=digest(stamp)
            or any(digest(root/k)!=h for k,h in d["tables"].items())):
        raise ValueError("Unverified analysis")
    with (root/TABLES[0]).open(encoding="utf-8",newline="") as stream:
        items = [pack(row) for row in csv.DictReader(stream)]
    events = record["primary"][KEY]["events"]
    periods = check_windows(items,d["phases"],events,d["pairs"])
    ref = read(stamp)
    speed = root/"price_search_continuity_timed.json"
    fast = read(speed)
    if (fast["mode"]!="timed" or fast["identity"]["binaries"]["buffer"]!=ref["native"]
            or not all(v["all"]["passed"] for v in fast["panels"].values())
            or (fast["first"],fast["last"])!=(451,500)):
        raise ValueError("Missing or different speed test")
    rates = {k:{name:v["all"]["sums"][name]["total"]/v["steps"] for name in ("buffer","combo")}
             for k,v in fast["panels"].items()}
    proof = dict(source=digest(name),events=digest(turns),template=digest(tpl),speed=digest(speed),
                 script=digest(Path(__file__)),tables=d["tables"])
    effects,proof["attribution"] = value_effects(root,periods,items)
    return dict(blocks=items,events=periods,counts=d["counts"],rates=rates,effects=effects),proof


def publish(root):
    data,proof = source(root)
    page = root/"price_local_view.html"
    template = WORK/page.name
    page.write_text(embed(template.read_text(encoding="utf-8"),data),encoding="utf-8",newline="\n")
    proof["page"] = digest(page)
    _atomic_write_json(page.with_suffix(".json"),proof)
    print(page, len(data["blocks"]),len(data["events"]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        publish(opt.results)
