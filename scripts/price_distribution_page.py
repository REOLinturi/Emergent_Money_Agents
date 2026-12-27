"""Build the stand-alone distribution report from audited volumes. No live simulation reads."""
import argparse
import json
from pathlib import Path
from scripts.acceptance_history import digest
from scripts.price_distribution_report import GROUPS, REPEAT_ROLES, REPEAT_KEYS
from scripts.price_chain_people import POSITIONS


def weighted(source, weights, rows):
    from scripts.price_chain_indices import KEY, MEASURES
    raw = json.loads(weights.read_bytes())
    if raw["source"] != digest(source):
        raise ValueError("Weights refer to another report")
    def key(r):
        return tuple(r[k] for k in (*KEY, "order", "group"))
    fields = ("share", *MEASURES)
    indices = {key(r): r["values"] for r in raw["detail"]}
    if len(indices)!=len(raw["detail"]) or indices.keys()!={key(r) for r in rows}:
        raise ValueError("Duplicate or incomplete index rows")
    openings = {tuple(r[k] for k in KEY): r["start"] for r in raw["windows"]}
    values = []
    for r in rows:
        record = dict(start=openings[key(r)[:-2]])
        for name, fractions in indices[key(r)].items():
            record[name] = [round(fractions[k],10) for k in fields]
        if not {"units","equal","cost"} <= record.keys():
            raise ValueError("Missing basic weights")
        values.append(record)
    return dict(measures=fields,indices=values)


def supplier_panel(raw, folder):
    """Include audited raw counts, not means over different sets of products."""
    from scripts.price_supplier_routes import CLASSES, CODES, RULES, START, END

    fields = ("people", "active", "outside", "multiple", "indirect_only", "production",
              "traced", "own", "direct", "one", "onward", "assembly", "farm_hub",
              "collector_wholesale", "no_pay_farm_hub", "no_pay_collector_wholesale")
    windows = []
    code = digest(Path(__file__).with_name("price_supplier_routes.py"))
    for name, info in raw["windows"].items():
        meta = info.get("consensus", {})
        if (meta.get("sample"), meta.get("end")) != (START, END):
            continue
        if meta["policy"] not in RULES or meta["seed"] not in CODES:
            continue
        prefix = f'{meta["population"]}_{meta["seed"]}_{meta["policy"]}'
        if name != prefix+"_300_150_50":
            raise ValueError(f"Different origin window {name}")
        doc = json.loads((folder/(prefix+".json")).read_bytes())
        if (doc["identifier"]["channel"] != info["extra"] or
                doc["identifier"]["script"] != code or doc["cycles"] not in (50,200)):
            raise ValueError(f"Mismatched supplier file {name}")
        for book in ("fifo", "lifo"):
            products = doc["results"][book]
            if len(products) != 30:
                raise ValueError("Incomplete supplier panel")
            row = {k:meta[k] for k in ("population","policy","seed","sample","end")}
            series = {c:[[p[c][k] for k in fields] for p in products] for c in CLASSES}
            windows.append(dict(**row, order=book, series=series))
    if not windows:
        raise ValueError("No matching supplier windows")
    return dict(supplierKeys=fields, suppliers=windows)


def joint_counts(verified, counts):
    """The joint replay refines the shared counts, never adds physical shipments."""
    parent = dict(pooled=("shared",),repeated=("shared",),same_prior=("repeated",),
                  pooled_repeat=("pooled","repeated"),pooled_same_prior=("pooled_repeat","same_prior"))
    names = ("count","links","two_sellers","two_producers","three_producers")
    compact = {key:{k:counts[key][k] for k in names} for key in ("shared",*parent)}
    for condition, bucket in compact.items():
        expected = "sales" if condition=="shared" else condition
        if expected in verified and bucket["count"]!=verified[expected]:
            raise ValueError(f"Different shared shipment count: {condition}")
        if (not all(type(v) is int and 0<=v<=bucket["count"] for v in bucket.values())
                or bucket["three_producers"]>bucket["two_producers"]
                or bucket["two_producers"]>bucket["two_sellers"]):
            raise ValueError(f"Inconsistent material counts: {condition}")
        for larger in parent.get(condition,()):
            if any(bucket[k]>compact[larger][k] for k in names):
                raise ValueError(f"Invalid shipment subset {condition}/{larger}")
    for k in names[1:]:
        if compact["shared"][k]!=verified[k]:
            raise ValueError(f"Different shared counts: {k}")
    return compact


def paired_shipments(raw, folder):
    method = digest(Path(__file__).with_name("price_collection_joint.py"))
    proof = digest(Path(__file__).with_name("price_collection_proof.py"))
    found = 0
    for name, info in raw["windows"].items():
        meta = info.get("consensus", {})
        if (meta.get("sample"), meta.get("end")) != (451,500):
            continue
        key = f'{meta["population"]}_{meta["seed"]}_{meta["policy"]}'
        doc = json.loads((folder/(key+".json")).read_bytes())
        if (name!=key+"_300_150_50" or info["cycles"]!=200 or doc["settled"]!=info["trades"]
                or doc["identifier"]!=dict(channel=info["extra"],method=method,proof=proof)
                or len(doc["goods"])!=30):
            raise ValueError(f"Mismatched joint shipments: {name}")
        for record, checked in zip(meta["goods"],doc["goods"],strict=True):
            for role in REPEAT_ROLES:
                record[role]["joint"] = joint_counts(record[role],checked[role]["counts"])
        found += 1
    if not found:
        raise ValueError("No matching joint shipments")


def focus_panel(raw, folder, suppliers):
    """Attach private turn constraints only when replay and consumption windows match."""
    fields = ("time_share", "stock_time", "own_time", "actual_lead", "agents", "most_frequent",
              "market_share", "talented", "gt_half", "full_time", "free_time", "space_time",
              "bid_time", "cause_lost_priority", "cause_no_room", "cause_limited_space",
              "cause_limited_time", "cause_low_ask", "score_alone", "cause_no_time",
              "capacity", "free_capacity", "shelf_capacity", "eligible_capacity", "actual_capacity")
    rows = []
    code = digest(Path(__file__).with_name("price_supplier_focus.py"))
    for name, info in raw["windows"].items():
        meta = info.get("consensus", {})
        start, end = meta.get("sample"), meta.get("end")
        if (start,end) not in ((451,500),(2981,3000)):
            continue
        key = f'{meta["population"]}_{meta["seed"]}_{meta["policy"]}'
        doc = json.loads((folder/f"{key}_{start}_{end}.json").read_bytes())
        expected = dict(first=start,cycle=end,population=meta["population"],contacts=100,goods=30,script=code)
        if any(doc[k]!=v for k,v in expected.items()) or digest(Path(info["channel"]))!=info["extra"]:
            raise ValueError(f"Different focus population or series {name}")
        detail = json.loads(Path(info["channel"]).read_bytes())
        if (doc["native"]!=detail["native"] or doc["folder"]!=detail["source"]
                or doc["audit"]!={k:digest(Path(__file__).with_name(k)) for k in (
                    "price_material_audit.py","observe_price_chains.py","run_price_trials.py")}):
            raise ValueError(f"Wrong focus environment: {name}")
        if doc["start"]==detail["start"]:
            p = Path(info["channel"])
            original = p.parent.with_name(p.parent.name.replace("price_channels_","price_chains_"))/p.name
            if (digest(original)!=detail["reference"] or detail["checkpoint"]!=doc["checkpoint"]
                    or json.loads(original.read_bytes())["verification"]!=doc["decisions"]):
                raise ValueError("Different production and chain replays")
        elif doc["start"]==450 and start==451 and suppliers is not None:
            # The abbreviated replay has an independent history hash in the supplier audit.
            ref = json.loads((suppliers/(key+".json")).read_bytes())
            if (ref["identifier"]["channel"]!=info["extra"] or ref["decisions"]!=doc["decisions"]
                    or ref["identifier"]["initial"]!=doc["checkpoint"] or ref["trades"]!=doc["trades"]):
                raise ValueError("Different supplier and capacity replays")
        else:
            raise ValueError("Missing common focus replay")
        row = {k:meta[k] for k in ("population","policy","seed","sample","end")}
        series = {}
        for role in ("actual","earlier","fastest"):
            goods = doc["results"][role]
            if [r["good"] for r in goods]!=list(range(30)):
                raise ValueError(f"Missing production estimates {name}")
            series[role] = [[round(r[k],10) for k in fields] for r in goods]
        rows.append(dict(**row,series=series))
    if not rows:
        raise ValueError("No matching production window")
    return dict(focusKeys=fields,focusPanel=rows)


def page(source, weights=None, suppliers=None, joint=None, focus=None):
    raw = json.loads(source.read_bytes())
    columns = ("population policy seed sample end order group unknown returned own "
               "at_least_2 mediated_of_all outside_of_all any_intermediary direct_outside not_linked "
               "one two three_plus collector collected_onward combined distributor full channel_full "
               "channel_loose mixed_split channel_collector mixed split wholesaler "
               "top_share origin_eff top_reach top_effective top_material top_far active effective "
               "stable_collector stable_distributor stable_full stable_full_edges").split()
    if not raw["detail"] or len(set(columns))!=len(columns):
        raise ValueError("Missing or repeated fields")
    collection = ("farm_hub farm_hub_mixed farm_hub_batch collector_hub collector_hub_retail "
                  "collector_trade_joint collector_wholesale collector_wholesale_batch "
                  "dual_source dual_via").split()
    collection += ["relaxed_"+k for k in collection]
    collection += ("contacts opportunity opportunity_eff arrived_three arrived_effective "
                   "sent_three sent_effective forward_three forward_effective").split()
    collection += ("tce_direct tce_one tce_two tce_long tce_pooled tce_other "
                   "tce_second_pooled tce_second_other larger_pooled larger_other "
                   "load_pooled load_other positions_pooled positions_other").split()
    collection.extend(f"fresh_{job}_{group}" for job in POSITIONS for group in
                      ("living_top","living_bottom","income_top","income_bottom","partners_top",
                       "assets_top","production_top","breadth_top","leader","again","top"))
    measured = any("farm_hub" in row for row in raw["detail"])
    if measured:
        columns.extend(collection)
    repeats = any("fresh_late_share" in row for row in raw["detail"])
    extra = ["fresh_late_share","fresh_early_share"]
    extra.extend(f"repeat_{cut}_{role}_{key}" for cut in ("strict","loose")
                 for role in REPEAT_ROLES for key in REPEAT_KEYS)
    if repeats:
        columns.extend(extra)
        columns.extend(k for k in sorted({k for r in raw["detail"] for k in r})
                       if k.startswith(("reach_", "assembly_", "passage_")))
    def record(row):
        required = columns[:columns.index("top_share")]
        if row["group"].startswith("g"):
            required += columns[columns.index("top_share"):columns.index("stable_collector")]
        else:
            required += columns[columns.index("stable_collector"):columns.index("stable_full_edges")+1]
        if measured:
            required += collection
        if "fresh_late_share" in row:
            required += extra
        if not set(required).issubset(row):
            raise ValueError(f"Missing measurements: {sorted(set(required)-row.keys())}")
        return [round(row[k],10) if isinstance(row.get(k),float) else row.get(k) for k in columns]
    rows = [record(row) for row in raw["detail"]]
    if len(set(columns))!=len(columns):
        raise ValueError("Repeated collection fields")
    partitions = {}
    spans = {}
    for z in raw["detail"]:
        key = tuple(z[k] for k in ("population","policy","seed","end"))
        cell = (z["order"],z["group"])
        part = partitions.setdefault(key,set())
        span = spans.setdefault((z["population"],z["policy"],z["end"]),z["sample"])
        if cell in part or z["sample"]>z["end"] or z["sample"]!=span:
            raise ValueError("Duplicate or misdated window")
        part.add(cell)
    expected = {(book,g) for book in ("fifo","lifo") for g in GROUPS}
    if len(partitions)!=len(raw["windows"]) or any(part!=expected for part in partitions.values()):
        raise ValueError("Incomplete paired window")
    data = dict(keys=columns,rows=rows,windows=len(raw["windows"]),
                trades=sum(r["trades"] for r in raw["windows"].values()))
    if joint is not None:
        paired_shipments(raw,joint)
    data["consensus"] = [z["consensus"] for z in raw["windows"].values() if "consensus" in z]
    data["groups"] = GROUPS
    if suppliers is not None:
        data.update(supplier_panel(raw,suppliers))
    if focus is not None:
        data.update(focus_panel(raw,focus,suppliers))
    if weights:
        data.update(weighted(source,weights,raw["detail"]))
    return (Path(__file__).with_name("price_distribution.html").read_text(encoding="utf-8")
            .replace("{{SOURCE}}",digest(source)[:12])
            .replace("{{DATA}}",json.dumps(data,ensure_ascii=True,allow_nan=False,
                                     separators=(",",":")).replace("<","\\u003c")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--suppliers",type=Path)
    p.add_argument("--joint",type=Path)
    p.add_argument("--focus",type=Path)
    args = p.parse_args()
    args.out.write_text(page(args.source,args.weights,args.suppliers,args.joint,args.focus),encoding="utf-8")
