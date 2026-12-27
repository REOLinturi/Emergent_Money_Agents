"""Cross-check the 24 scale experiments and the separate follow-up of four supply chains."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_view import embed
from scripts.price_grid_analysis import DIMENSIONS, MEASURES, SCRIPTS, compare
from scripts.price_relationships import BOOKS, DATES, FILES, GATES, JOBS
from scripts.run_price_grid import END, NEW, RULE, SEEDS

WINDOWS = ("101-500", "401-500")
CATEGORIES = ("kept_role", "sale_only", "other_contact", "lapsed")
KINDS = ("mutual", "seller_only", "buyer_only", "neither")


def validate_cells(panel,seed):
    shaped = tuple(f"{n}_{m}_{k}" for n,m in DIMENSIONS for k in RULE)
    cells = panel["cases"]
    if set(cells)!=set(shaped):
        raise ValueError(f"{seed}: missing scale or rule")
    rows = []
    for period in WINDOWS:
        for field in MEASURES:
            x = {(n,m):{k:cells[f"{n}_{m}_{k}"]["summary"][period][field] for k in RULE}
                 for n,m in DIMENSIONS}
            for q in compare(x):
                rows.append(dict(seed=seed,period=period,metric=field,**q))
    if rows!=panel["comparisons"]:
        raise ValueError("Conditional effects and source values disagree")
    return rows


def scales(root):
    path = root/"price_grid.json"
    d = json.loads(path.read_bytes())
    flat = path.with_suffix(".csv")
    if (d["original_only"] or set(d["results"])!={str(k) for k in SEEDS}
            or d["methods"]!={p:digest(Path(__file__).with_name(p)) for p in SCRIPTS}
            or d["table"]!=digest(flat)):
        raise ValueError("Unverified or incomplete scale comparison")
    result, csv_rows = {}, []
    for seed in SEEDS:
        panel = d["results"][str(seed)]
        csv_rows.extend(validate_cells(panel,seed))
        cells = {}
        for (n,m) in DIMENSIONS:
            for k in RULE:
                key = f"{n}_{m}_{k}"
                row = panel["cases"][key]
                if (row["cycles"]!=END or row["settled"]<=0
                        or (row["verification"] is not None)!=((n,m,k) in NEW)):
                    raise ValueError("Unknown observation provenance")
                phases = row["phases"]["10_0"]
                wave = phases["counts"]["10"]
                if not 0<=wave["joint_recovered"]<=wave["production_and_trade"]<=wave["broad"]<=wave["drops"]:
                    raise ValueError("Inconsistent event counts")
                cells[key]=dict(summary={p:{f:row["summary"][p][f] for f in MEASURES} for p in WINDOWS},
                                counts=wave, worst=phases["worst"], negative=row["negative"],
                                trades=row["settled"],reference=row["reference"])
        result[str(seed)] = cells
    with flat.open(encoding="utf-8",newline="") as stream:
        if [{k:str(v) for k,v in r.items()} for r in csv_rows]!=list(csv.DictReader(stream)):
            raise ValueError("Scale table does not reproduce summary")
    return result


def validate_relationship(row,book):
    counts = ("origin","continued","sale_only","contact_only","broken","ongoing_contact",
              "same_sale","absent","future","entrants","other_buyer","sender_continued",
              "next","final","later_only")
    if (any(not isinstance(row[k],int) or row[k]<0 for k in counts)
            or row["continued"]+row["sale_only"]!=row["same_sale"]
            or row["same_sale"]+row["contact_only"]!=row["ongoing_contact"]
            or row["broken"]+row["ongoing_contact"]!=row["origin"] or row["absent"]>row["broken"]
            or row["future"]!=row["continued"]+row["entrants"]
            or row["sender_continued"]!=row["other_buyer"]+row["continued"]
            or row["sender_continued"]>row["origin"] or row["later_only"]+row["continued"]!=row["final"]
            or not row["continued"]<=row["next"]<=row["origin"]-row["later_only"]):
        raise ValueError("Inconsistent role continuity")
    network = row["network"]
    for field in (*CATEGORIES,"all"):
        q = network[field]
        if (not 0<=q["mutual_all_dates"]<=q["any_direction_all_dates"]<=q["total"]-q["never"]
                or q["never"]<0):
            raise ValueError("Impossible daily contacts")
        for t in ("t500","t525","t550"):
            v = q[t]
            if (any(v[k]<0 for k in KINDS) or q["total"]!=sum(v[k] for k in KINDS)
                    or q["never"]>v["neither"] or q["mutual_all_dates"]>v["mutual"]
                    or q["any_direction_all_dates"]>q["total"]-v["neither"]):
                raise ValueError("Inconsistent contact snapshot")
            if field=="all" and any(v[k]!=sum(network[z][t][k] for z in CATEGORIES) for k in KINDS):
                raise ValueError("Inconsistent snapshot by role")
    for source,key in zip((*CATEGORIES,"all"),("continued","sale_only","contact_only","broken","origin"),strict=True):
        if network[source]["total"]!=row[key]:
            raise ValueError("Trading and contact samples are not identical")
    for i in ("1","2","3","4"):
        if book=="joint":
            if "volume"+i in row:
                raise ValueError("Do not pool superficially overlapping lots")
        elif not 0<=row["from_retained"+i]<=row["from_origin"+i]+1.e-6<=row["volume"+i]+2.e-6:
            raise ValueError("Continuation quantity exceeds all eligible shipments")


def selected(record,seed,label):
    raw = record["roles"]
    for role in JOBS:
        for b in BOOKS:
            for gate in GATES:
                validate_relationship(raw[role][b][str(gate)],b)
        for g in map(str,GATES):
            for field in ("origin","continued","future"):
                if any(raw[role]["joint"][g][field]>raw[role][b][g][field] for b in BOOKS if b!="joint"):
                    raise ValueError("Consensus exceeds an individual book")
    for part in ("early","later"):
        side = record[part]
        if (side["metrics"]["cycles"]!=50 or side["metrics"]["start"]!=(450 if part=="early" else 500)
                or side["attempts"]<side["metrics"]["trades"]):
            raise ValueError("Incomplete follow-up history")
    if record["later"]["restart"]!={"start":525,"end":550}:
        raise ValueError("Missing second-half restart")
    witness = record["example"] if seed==2129 and label=="V" else None
    if witness:
        if (witness["pair"]!=[15,6031,6423] or [len(e["dates"]) for e in witness["joint"][:2]]!=[6,10]
                or set(witness["list_dates"])!={"buyer","seller"}):
            raise ValueError("Incorrect preselected witness")
        for i,half in enumerate(witness["joint"]):
            first = (451+i*25)
            dates = set(half["dates"])
            if (any(t<first or t>=first+25 for t in dates)
                    or dates!=set(witness["fifo"][i]["dates"]) & set(witness["lifo"][i]["dates"])
                    or i>=2 and not dates.issubset(witness["trades"]["out"][i-2])):
                raise ValueError("Inconsistent dates for the witness")
    return dict(roles=raw,example=witness,fresh=record["later"]["fresh_external"],
                attempted=record["later"]["attempts"],trades=record["later"]["metrics"]["trades"])


def relationships(root, grid):
    path=root/"price_relationships.json"
    data=json.loads(path.read_bytes())["cases"]
    files={p:digest(Path(__file__).with_name(p)) for p in FILES}
    answer={}
    for seed in SEEDS:
        for label in "AV":
            tag=f"{seed}_{RULE[label]}"
            row=data[tag]
            if row["inputs"]["methods"]!=files or row["inputs"]["table"]!=digest(root/"price_sale_day_apv.json"):
                raise ValueError("Different role assignment or verification source")
            if row["inputs"]["prior"]!=digest(root/"price_sale_days"/f"30_{tag}.json"):
                raise ValueError("Wrong baseline for channel persistence")
            cell = grid[str(seed)][f"10000_30_{label}"]
            source = row["inputs"]["stamp"]["manifest"]
            if (cell["trades"]<row["early"]["metrics"]["trades"]
                    or cell["reference"] != source["history"] or source["dimensions"]!=[10000,30,100]):
                raise ValueError("Impossible history")
            answer[str(seed)+label]=selected(row,seed,label)
    if len(data)!=len(answer) or DATES!=51:
        raise ValueError("Unexpected follow-up scope")
    return answer


def make_rows(data):
    for tag,study in data.items():
        for role, records in study["roles"].items():
            for book, gates in records.items():
                for limit, values in gates.items():
                    row=dict(case=tag,role=role,book=book,days=int(limit))
                    row.update({k:v for k,v in values.items() if k!="network"})
                    for group,amounts in values["network"].items():
                        for measurement, value in amounts.items():
                            key=group+"_"+measurement
                            if isinstance(value,dict):
                                for kind,n in value.items():
                                    row[key+"_"+kind]=n
                            else:
                                row[key]=value
                    yield row


def validate_scores(rows):
    for outcome in rows.values():
        for key,r in outcome["alternatives"].items():
            if (r["count"]!=outcome["sample"] or r["risk"]!=outcome["observed"]
                    or not 0<=r["identified"]<=min(r["missed"],r["warned"])
                    or max(r["missed"],r["warned"])>r["count"]
                    or not 0<=2*r["pairs"]<=r["overlap"]<=r["count"]):
                raise ValueError("Invalid risk count")
            if outcome["changes"][key]!=outcome["brier"][key]-outcome["brier"]["work"]:
                raise ValueError("Different predictor reference")
            if not all(0<=v<=1 for v in outcome["brier"].values()):
                raise ValueError("Invalid forecast error")


def validation(root):
    path=root/"price_shelf_memory.json"
    d=json.loads(path.read_bytes())
    table=path.with_suffix(".csv")
    if (set(d["cases"])!={"30","100"} or (d["history"],d["horizon"],d["first"],d["last"])!=(4,4,455,496)
            or d["table"]!=digest(table)):
        raise ValueError("Wrong shelf diagnostic")
    for m,c in d["cases"].items():
        for seed in SEEDS:
            panel=c["results"][str(seed)]
            source=c["proof"][str(seed)]
            if (source["original"]!=digest(root/"price_sale_days"/f"{m}_{seed}_stocked-hold.json")
                    or source["observed"]!=digest(root/"price_sale_day_apv.json")):
                raise ValueError("Different mobile household sample")
            for q in panel.values():
                validate_scores(q)
    return {f"{m}.{s}":d["cases"][m]["results"][str(s)] for m in d["cases"] for s in SEEDS}


def validate_pair(case, old, followed):
    for job in JOBS:
        info = case["roles"][job]
        row = old["roles"][job]["joint"]["3"]
        if (any(row[k]!=n for k,n in info["check"].items()) or info["repeat"]>row["same_sale"]
                or info["repeat"]<row["continued"]):
            raise ValueError("Different role assignment")
        for test in info["tests"].values():
            expected = dict(role=row["continued"],next_role=row["next"],final_role=row["final"],
                            repeat=info["repeat"],any_sale=row["same_sale"])
            if (test["exposed"]+test["excluded"]!=row["origin"]
                    or test["exposed"]>case["pool"] or test["controls"]>case["pool"]):
                raise ValueError("Different customer sample")
            for flag, total in expected.items():
                z=test["results"][flag]
                if (total!=z["total"] or not 0<=z["events"]<=min(total,test["exposed"])
                        or not 0<=z["support"]<=test["exposed"]
                        or (test["exposed"]==0)!=(z["expected"] is None)):
                    raise ValueError("Unmatched repeats")
    if (followed["links"]!=case["roles"]["onward"]["check"]["origin"]
            or followed["trades"]!=sum(v["trades"] for v in case["replays"])
            or len(followed["panels"])!=2):
        raise ValueError("Different stock study")
    for start,p in zip((501,526),followed["panels"],strict=True):
        if (p["first"]!=start or p["last"]!=start+24 or sum(p["reason"].values())!=followed["links"]
                or max(p["reason"].values())>followed["links"] or min(p["reason"].values())<0
                or not 0.<=p["bound"]<=1.):
            raise ValueError("Inconsistent transfers")
        for group in p["buyers"].values():
            if not (0<=group["funded"]["count"]<=group["still_sends"]["count"]
                    <=group["pause"]["count"]<=group["all"]["count"]<=followed["links"]):
                raise ValueError("Inconsistent counts for consolidated recipients")
        if "example" in p:
            for r in p["example"].values():
                validate_stock(r,start)


def validate_stock(r,start):
    days = r["days"]
    if ([v["cycle"]for v in days]!=list(range(start,start+25)) or r["start"]!=days[0]["opening"]
            or r["end"]!=days[-1]["closing"] or r["final_limit"]!=days[-1]["limit"]):
        raise ValueError("Missing or repeated inventory observation")
    for key in ("consumption","production","spoilage","outgoing","friction","incoming"):
        if (r[key]!=sum(day[key] for day in days)
                or any(not 0<=day[key]<float("inf") for day in days)):
            raise ValueError("Different transferred amount")
    prev = r["start"]
    for day in days:
        expected = prev + day["production"] + day["incoming"] - day["consumption"] - day["outgoing"] - day["spoilage"]
        if (day["opening"]!=prev or day["friction"]>day["outgoing"]
                or abs(expected-day["closing"])>1.e-5+2.e-6*(day["production"]+day["spoilage"]+day["consumption"])):
            raise ValueError("Unbalanced daily inventory")
        prev = day["closing"]


def followups(root,roles):
    customer=root/"price_customer_match.json"
    stock=root/"price_drawdown.json"
    prior=root/"price_relationships.json"
    x,y=(json.loads(p.read_bytes()) for p in (customer,stock))
    if (x["inputs"]["relation"]!=digest(prior) or x["table"]!=digest(customer.with_suffix(".csv"))
            or y["customers"]!=digest(customer) or len(x["cases"])!=4 or len(y["cases"])!=4
            or any(digest(Path(__file__).with_name(k))!=v for k,v in y["methods"].items())):
        raise ValueError("Different pairs or accounts")
    result={}
    for seed in SEEDS:
        for label in "AV":
            key = str(seed)+label
            tag = f"{seed}_{RULE[label]}"
            row = x["cases"][tag]
            follow = y["cases"][tag]
            validate_pair(row,roles[key],follow)
            result[key] = dict(customers=row,stock=follow["panels"])
    return result


def heldout(root):
    path = root/"price_shelf_future.json"
    r = json.loads(path.read_bytes())
    original = root/"price_shelf_memory.json"
    training = json.loads(original.read_bytes())
    control = root/"price_relationships.json"
    chains = json.loads(control.read_bytes())["cases"]
    if (r["training"]!=digest(original) or r["controls"]!=digest(control)
            or r["table"]!=digest(path.with_suffix(".csv"))
            or (r["first"],r["last"],r["primary"])!=(505,546,"drain_10")
            or any(digest(Path(__file__).with_name(k))!=v for k,v in r["methods"].items())):
        raise ValueError("Different historical forecast")
    data = {}
    more = 0
    for m in ("30","100"):
        c = r["cases"][m]
        for s in map(str,SEEDS):
            z = c["followup"][s]
            if (c["proof"][s]!=training["cases"][m]["proof"][s]
                    or (z["metrics"]["start"],z["metrics"]["cycles"])!=(500,50)
                    or not 0<=z["balance_bound"]<=1 or set(z["states"])!={"525","550"}
                    or set(c["results"][s])!={"first","all"}):
                raise ValueError("Missing later outcomes")
            if m=="30":
                old = chains[s+"_stocked-hold"]["later"]
                if any(old[k]!=z[k] for k in ("metrics","attempts","journal","states")):
                    raise ValueError("Different continuation in stock and sales studies")
            else:
                if z["restart"]!="checked":
                    raise ValueError("No second half replay")
                more += z["metrics"]["trades"]
            for mode in ("first","all"):
                for which in ("results","same","delivered"):
                    validate_scores(c[which][s][mode])
                for event,outcome in c["results"][s][mode].items():
                    other=c["same"][s][mode][event]
                    physical=c["delivered"][s][mode][event]
                    if (other["alternatives"]!=outcome["alternatives"]
                            or physical["sample"]!=outcome["sample"]
                            or not 0<=z["class_changes"][event][mode]<=outcome["sample"]
                            or not z["class_changes"][event][mode] and outcome!=physical):
                        raise ValueError("Forecast inputs changed")
            data[m+"."+s]=dict(test=c["results"][s],same=c["same"][s],physical=c["delivered"][s],
                               changed=z["class_changes"])
    return dict(data=data,new_trades=more)


def validate_sources(row):
    if (any(type(x)!=int or x<0 for x in row.values())
            or not row["future"]==row["entrants"]+row["continued"]
            or not row["origin"]>=row["continued"]>=max(row["same_supplier"],row["same_customer"])
            or not min(row["same_supplier"],row["same_customer"])>=row["both"]>=row["route"]
            or row["neither"]+row["same_supplier"]+row["same_customer"]-row["both"]!=row["continued"]
            or not min(row["paths"],row["paths_later"])>=row["paths_left"]>=row["route"]
            or not min(row["buyers"],row["buyers_later"])>=row["buyers_left"]>=row["same_customer"]
            or not row["sources"]>=row["sources_left"]>=row["same_supplier"]):
        raise ValueError("Invalid nested counts for assembly")


def sourcing(root,roles):
    from scripts.price_sourcing import ROLES, MODES, combine, check_prior

    path=root/"price_sourcing.json"
    r=json.loads(path.read_bytes())
    stamp=r["inputs"]
    if (r["table"]!=digest(path.with_suffix(".csv"))
            or set(r["cases"])!={f"{m}_{s}" for m in (30,100) for s in SEEDS}
            or set(stamp["files"])!={"price_shelf_future.json","price_relationships.json","price_shelf_memory.json"}
            or any(digest(root/k)!=v for k,v in stamp["files"].items())
            or any(digest(Path(__file__).with_name(k))!=v for k,v in stamp["sources"].items())):
        raise ValueError("Different assembly study")
    future=json.loads((root/"price_shelf_future.json").read_bytes())["cases"]
    output={}
    for key,c in r["cases"].items():
        m,s=c["goods"],c["seed"]
        earlier=future[str(m)]["proof"][str(s)]
        later=future[str(m)]["followup"][str(s)]
        a,b=c["checks"]["450"],c["checks"]["500"]
        if (len(c["products"])!=m or f"{m}_{s}"!=key or a["metrics"]!=earlier["experiment"]
                or b["metrics"]!=later["metrics"] or a["attempts"]!=earlier["attempts"]
                or b["attempts"]!=later["attempts"]):
            raise ValueError("Different underlying trading days")
        selected={}
        for band in MODES:
            if band=="extra" and m==30:
                continue
            recomputed=combine(c["products"],band)
            if recomputed!=c["bands"][band]:
                raise ValueError("Inconsistent totals across goods")
            if m==30:
                check_prior(recomputed,roles[str(s)+"V"]["roles"])
            selected[band]=recomputed
        for g,item in enumerate(c["products"]):
            if g>=30:
                break
            selected[str(g)]={r:{"joint":{"3":item[r]["joint"]["3"]}} for r in ROLES}
        for item in selected.values():
            for by_job in item.values():
                for method in by_job.values():
                    for row in method.values():
                        validate_sources(row)
        output[key]=selected
    return output


def checked_switch(row, prior, later_count):
    from scripts.price_supplier_switch import validate

    if any(type(x) != int or x < 0 for x in row.values()):
        raise ValueError("Invalid supplier count")
    if (row["later_links"] != later_count or type(later_count) != int or
            row["newcomers"] != prior["entrants"] or
            not row["listed_and_sold"] <= row["same_product"] or
            row["listed_and_traded"] > row["lost"] - row["trade_gap"] or
            not row["reciprocal"] <= row["listed"] <= row["lost"] - row["never_listed"] or
            row["reverse"] > row["lost"] - row["trade_gap"] or
            row["both_short"] > min(row["own"], row["direct"])):
        raise ValueError("Invalid supplier follow-up")
    return validate(row, prior)


def switches(root):
    from scripts.price_supplier_switch import BLOCKS, BOOKS

    path = root / "price_supplier_switch.json"
    changes = json.loads(path.read_bytes())
    proof = changes["inputs"]
    before = root / "price_sourcing.json"
    original = json.loads(before.read_bytes())["cases"]
    if (changes["table"] != digest(path.with_suffix(".csv"))
            or changes["code"] != digest(Path(__file__).with_name("price_supplier_switch.py"))
            or set(changes["cases"]) != set(original) or proof["sourcing"] != digest(before)
            or any(digest(Path(__file__).with_name(k)) != v for k,v in proof["sources"].items())):
        raise ValueError("Supplier comparison is out of date")
    out = {}
    for key, c in changes["cases"].items():
        m = original[key]["goods"]
        specs = {f"{b}_{d}" for b,d in BOOKS}
        if (f"{m}_{c['seed']}" != key or c["goods"] != m or not c["input"]
                or set(c["series"]) != specs or set(c["bands"]) != specs):
            raise ValueError("Unexpected supplier groups")
        for book, days in BOOKS:
            variant = f"{book}_{days}"
            data = c["series"][variant]
            for item, row, later in zip(original[key]["products"], data, c["followup"], strict=True):
                checked_switch(row, item["onward"][book][str(days)], later[variant])
            if len(data) != m or len({tuple(sorted(x)) for x in data}) != 1:
                raise ValueError("Inconsistent supplier observations")
            groups = {label:{k:sum(r[k] for r in data[lo:hi]) for k in data[0]}
                      for label,(lo,hi) in BLOCKS.items() if lo < m}
            if c["bands"][variant] != groups:
                raise ValueError("Supplier totals changed")
        out[key] = dict(series=c["series"], bands=c["bands"])
    return out


def publish(root):
    grid=scales(root)
    data=relationships(root,grid)
    shelf=validation(root)
    extensions=followups(root,data)
    test=heldout(root)
    rows=list(make_rows(data))
    if len(rows)!=4*len(JOBS)*len(BOOKS)*len(GATES):
        raise ValueError("Incomplete persistence comparison")
    table=root/"price_relationships.csv"
    with table.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                              lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    template=Path(__file__).with_name("price_grid_view.html")
    rendered=embed(template.read_text(encoding="utf-8"),dict(grid=grid,roles=data,risk=shelf,
                                                            extensions=extensions,heldout=test,
                                                            source=sourcing(root,data),
                                                            upstream=switches(root)))
    target=root/"price_grid.html"
    target.write_text(rendered,encoding="utf-8",newline="\n")
    evidence={f.name:digest(f) for f in (template,Path(__file__),target,table,
              root/"price_grid.json",root/"price_relationships.json",root/"price_shelf_memory.json",
              root/"price_grid.csv",root/"price_shelf_memory.csv",root/"price_customer_match.json",
              root/"price_customer_match.csv",root/"price_drawdown.json",root/"price_shelf_future.json",
              root/"price_shelf_future.csv",root/"price_sourcing.json",root/"price_sourcing.csv",
              root/"price_supplier_switch.csv",root/"price_supplier_switch.json")}
    _atomic_write_json(root/"price_grid_report.json",dict(files=evidence,cells=24,roles=len(rows)))
    print("24 scale trials,",len(rows),"role panels, 4 shelf studies",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("experiment_results"))
    _worker_setup(8)
    with AwakeGuard():
        publish(parser.parse_args().results)
