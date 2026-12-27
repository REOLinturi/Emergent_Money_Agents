"""Join preregistered role evidence and separate onward-only sensitivity runs."""
import argparse
import csv
from pathlib import Path
import json
import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_chain_events import POLICIES
from scripts.price_chain_people import POSITIONS
from scripts.price_chain_summary import div

GROUPS = {"all":(0,30),"rare":(0,8),"middle":(8,22),"common":(22,30),
          **{f"g{i}":(i,i+1) for i in range(30)}}
COLLECTION = ("farm_hub","farm_hub_mixed","farm_hub_split","farm_hub_batch",
              "farm_hub_no_pay","collector_hub","collector_hub_retail","collector_hub_onward",
              "collector_trade","collector_trade_joint","collector_trade_batch",
              "collector_trade_no_pay","collector_wholesale","collector_wholesale_batch",
              "collector_wholesale_no_pay","dual_source","dual_direct","dual_via","farm_any","farm_overlap")


REPEAT_ROLES = ("farm_hub", "collector_wholesale", "collector_trade_joint")
REPEAT_TALLIES = ("senders", "regular_senders", "links", "regular_links", "old_links",
                  "shipments", "repeated_shipments")
REPEAT_RATES = ("matched_first", "matched_both", "established_link", "matched_link",
                "matched_triad", "matched_link_pooled", "matched_link_no_pay",
                "expected_first", "expected_link", "expected_established", "expected_triad")
REPEAT_KEYS = REPEAT_RATES+REPEAT_TALLIES+("early_share", "late_share", "matched_share",
                                         "link_fraction", "shipment_fraction")


ASSEMBLY = ("two_sellers", "three_sellers", "other_10", "other_25", "two_producers",
            "three_producers", "other_10_direct", "other_25_direct")


def assembly(products):
    if not any("assembly" in p for p in products):
        return {}
    if not all("assembly" in p for p in products):
        raise ValueError("Missing stock constraint")
    out = {}
    for kind in ("immediate", "storage", "payment", "all"):
        parts = [by_kind for p in products for half in p["assembly"].values()
                 for role, by_kind in half.items() if kind=="all" or role==kind]
        if len(parts) != len(products)*(6 if kind=="all" else 2):
            raise ValueError("Missing assemblies")
        for field in ("events","net"):
            base = f"assembly_{kind}_{field}_"
            denom = sum(z["total"][field] for z in parts)
            out[base+"total"] = denom
            for k in ASSEMBLY:
                num = sum(z[k][field] for z in parts)
                if not 0 <= num <= denom*(1.+1.e-10):
                    raise ValueError("Invalid material bound")
                out[base+k] = div(num,denom)
    return out


def passage(products):
    if not any("breadth" in p for p in products):
        return {}
    if not all("breadth" in p for p in products):
        raise ValueError("Incomplete cross section")
    out = {}
    volume = sum(p["breadth"]["all"]["total"] for p in products)
    for label in ("all","no_immediate"):
        for count in range(1,6):
            name = f"passage_{label}_{count}_"
            data = [p["breadth"][label]["deliveries"][str(count)] for p in products]
            total = sum(v["qty"] for v in data)
            out[name+"share"] = div(total,volume)
            out[name+"products"] = sum(v["qty"] > 0. for v in data)
            # Width is a within-product quantity. Never treat a farmer who makes two
            # products as two distinct members of a single supply network.
            keep = [r for r in data if r["qty"]>0.]
            for j in range(count+1):
                for kind in ("people","effective"):
                    out[name+f"{kind}_{j}"] = div(sum(v["qty"]*v["steps"][j][kind] for v in keep),total)
            if count >= 2:
                for kind in ("people","effective"):
                    tight = [v for v in keep if min(z[kind] for z in v["steps"][1:-1]) <
                             min(v["steps"][i][kind] for i in (0,-1))-1.e-10]
                    out[name+"narrow_"+kind] = div(sum(z["qty"] for z in tight),total)
                    if count == 4:
                        shape = np.array([[x[kind] for x in v["steps"]] for v in keep]).reshape(-1,5)
                        left = shape[:,1] < shape[:,0]-1.e-10
                        right = shape[:,3] < shape[:,4]-1.e-10
                        center = (shape[:,2] < np.minimum(shape[:,1],shape[:,3])-1.e-10)
                        for k,mask in (("assembly",left), ("retail",right), ("ends",left & right),
                                       ("waist",center), ("funnel",left & right & center)):
                            out[name+k+"_"+kind] = div(sum(v["qty"] for v,ok in zip(keep,mask) if ok),total)
    return out


def recurrence(products):
    if not any("repeat" in p for p in products):
        return {}
    if not all("repeat" in p for p in products):
        raise ValueError("Incomplete repeat coverage")
    out = {}
    total = {k:sum(v["repeat"][k] for v in products)
             for k in ("early","late","early_all","late_all")}
    for label in ("early","late"):
        out["fresh_"+label+"_share"] = div(total[label],total[label+"_all"])
    for cut in ("strict","loose"):
        for role in REPEAT_ROLES:
            cells = [v["repeat"][cut][role] for v in products]
            q = {k:sum(z[k] for z in cells) for k in ("early","late",*REPEAT_RATES,*REPEAT_TALLIES)}
            if (not all(np.isfinite(v) and v>=0 for v in q.values()) or
                    q["late"]>total["late"]*1.000000001 or
                    any(q[k]>q["late"]*1.000000001 for k in REPEAT_RATES) or
                    q["regular_links"]>min(q["links"],q["old_links"]) or
                    q["repeated_shipments"]>q["shipments"]):
                raise ValueError("Repeat coverage out of bounds")
            rates = {k:div(q[k],q["late"]) for k in REPEAT_RATES}
            rates.update({k:q[k] for k in REPEAT_TALLIES})
            rates.update(early_share=div(q["early"],total["early"]),
                         late_share=div(q["late"],total["late"]),
                         matched_share=div(q["matched_link"],total["late"]),
                         link_fraction=div(q["regular_links"],q["links"]),
                         shipment_fraction=div(q["repeated_shipments"],q["shipments"]))
            out.update({f"repeat_{cut}_{role}_{key}":rates[key] for key in REPEAT_KEYS})
    return out


def join(report,extra,book,which):
    if (report["source"]!=extra["source"] or report["sample"]!=extra["begin"] or
            report["first"]!=extra["start"]+1 or report["end"]!=extra["end"] or
            report["sha"]!=extra["reference"] or report["settled"]!=extra["trades"] or
            report["dimensions"]!=extra["dimensions"] or report["matched_cycles"]!=report["end"]-extra["start"]):
        raise ValueError("Mismatched paired histories")
    x = report[book]
    begin,end = GROUPS[which]
    v = x["all"]["products"][begin:end]
    w = extra[book][begin:end]
    early = extra["bounds"]
    volume = sum(g["traced"] for g in v)
    total = sum(g["consumed"] for g in v)
    np.testing.assert_allclose(total,sum(early["all"][begin:end]),rtol=1.e-9)
    def weighted(section,field):
        return div(sum((g[section][field] or 0.)*g["traced"] for g in v),volume)
    out = dict(order=book,group=which,total=total,traced=volume,
               unknown=div(sum(g["sources"]["unknown"]*g["consumed"] for g in v),total),
               returned=div(sum(g["sources"]["loop"]*g["consumed"] for g in v),total),
               own=div(sum((g["sources"]["own"]+g["sources"]["own_shelf"])*g["consumed"] for g in v),total),
               outside_over100=div(sum(g["above100"] for g in w),volume))
    for j in range(4):
        out[f"at_least_{j+1}"] = div(sum(early["forced"][j][begin:end]),total)
    keys = ("any_intermediary","direct_outside","not_linked","one","two","three_plus",
            "legs","mixed","split","mixed_split","mixed_split_no_payment","any_payment","relay_payment")
    for field in keys:
        out[field] = weighted("routes",field)
    for field in ("collector","collector_mixed","distributor","combined","wholesaler",
            "full","full_no_payment","full_mixed_split","converge_diverge",
            "collected_onward","independent_ends","independent_full"):
        out[field] = weighted("strict",field)
    out["loose"] = weighted("loose","full")
    for field in ("collector","distributor","full","converge_diverge","full_batches","independent_full",
                  "independent_ends","forward_mixed","full_no_payment"):
        out["channel_"+field] = div(sum(g["strict"][field] for g in w),volume)
    out["channel_loose"] = div(sum(g["loose"]["full"] for g in w),volume)
    if "collection" in w[0]:
        for field in COLLECTION:
            out[field] = div(sum(g["collection"][field] for g in w),volume)
            out["relaxed_"+field] = div(sum(g["relaxed"][field] for g in w),volume)
    out.update(recurrence(w))
    out.update(assembly(w))
    out.update(passage(w))
    if "local" in w[0]:
        agents = [g["local"] for g in w]
        subjects = sum(g["people"] for g in agents)
        out["contacts"] = div(sum(g["slots"] for g in agents),subjects)
        for field in ("opportunity","opportunity_eff"):
            out[field] = div(sum(g[field] for g in agents),subjects)
        for stage in ("arrived","sent","forward"):
            for field in ("any","three","effective","available","three_weight","eff_weight"):
                denom = volume if field.endswith("_weight") else subjects
                out[f"{stage}_{field}"] = div(sum(g[stage][field] for g in agents),denom)
    if "costs" in w[0]:
        for stage in ("direct","one","two","long","pooled","other"):
            part = [g["costs"][stage] for g in w]
            def combined(k):
                return sum(z[k] for z in part)
            amt = combined("net")
            gross = combined("source" if stage not in ("pooled","other") else "origin")
            out["tce_"+stage] = div(gross-amt,gross)
            if stage in ("pooled","other"):
                out["larger_"+stage] = div(combined("larger"),amt)
                out["tce_second_"+stage] = div(combined("cost_sum"),amt)
                out["tce_load_"+stage] = div(combined("load_sum")-combined("load_net"),combined("load_sum"))
                out["load_"+stage] = div(combined("load_sum"),combined("opportunities"))
                out["positions_"+stage] = combined("opportunities")
    if "who" in w[0]:
        for role in POSITIONS:
            cohorts = [g["who"][role] for g in w]
            weight = sum(z["total"] for z in cohorts)
            for key in ("largest","top","again","leader","living_top","living_bottom","income_top",
                        "income_bottom","breadth_top","partners_top","assets_top","production_top"):
                out[f"fresh_{role}_{key}"] = div(sum(z[key] for z in cohorts),weight)
    out["mediated_of_all"] = div((out["any_intermediary"] or 0.)*volume,total)
    out["brief_no_payment_floor"] = max(0.,(out["any_intermediary"] or 0.)-(out["any_payment"] or 0.))
    out["outside_no_payment_floor"] = max(0.,(out["direct_outside"] or 0.)-(out["any_payment"] or 0.))
    out["outside_of_all"] = div((out["direct_outside"] or 0.)*volume,total)
    out["not_linked_of_all"] = div((out["not_linked"] or 0.)*volume,total)
    if begin+1==end:
        leader = w[0]["reach"]
        if "reach_detail" in w[0]:
            for kind, values in w[0]["reach_detail"].items():
                for label in ("top","maximum","above100","recipients"):
                    out[f"reach_{kind}_{label}"] = values[label]
                out[f"reach_{kind}_share"] = div(values["amount"],volume)
        out.update(origin_count=v[0]["origin"]["origins"],origin_eff=v[0]["origin"]["effective"],
                   top_share=div(leader["share"],volume),top_far=div(leader["far"],leader["share"]),
                   top_reach=leader["reached"],top_effective=leader["effective"],
                   top_material=leader["substantial"],active=v[0]["output"]["count"],
                   effective=v[0]["output"]["effective"],production_top=v[0]["output"]["top"])
    else:
        z = x["late"]["total" if which=="all" else which]["strict"]
        for field in ("stable_collector","stable_distributor","stable_combined","stable_ends",
                      "stable_full","stable_full_edges","prior_full","fresh_full_share",
                      "stable_short_edges","fresh_ends_share","known_edges"):
            out[field] = z[field]
    return out


def collect(pairs):
    rows = []
    used = {}
    for summary,folder in pairs:
        artifact = json.loads(summary.read_bytes())
        for key,z in artifact["windows"].items():
            f = folder/(key+".json")
            extra = json.loads(f.read_bytes())
            person,arm = Path(z["source"]).name.split("_",maxsplit=1)
            if z["dimensions"][1:]!=[30,100]:
                raise ValueError("Incorrect scale")
            n = z["dimensions"][0]
            ident = f"{n}_{key}"
            if ident in used:
                raise ValueError("Duplicate comparison")
            used[ident] = dict(trades=z["settled"],cycles=z["matched_cycles"],original=z["sha"],
                           extra=digest(f),chain=summary.as_posix(),channel=f.as_posix())
            if "consensus" in extra["fifo"][0]:
                if any(a["consensus"]!=b["consensus"] or a.get("assembly")!=b.get("assembly") for a,b in
                       zip(extra["fifo"],extra["lifo"],strict=True)):
                    raise ValueError("Conflicting cross-book comparison")
                used[ident]["consensus"] = dict(population=n,policy=arm,seed=int(person),
                                                end=z["end"],sample=z["sample"],
                                                goods=[p["consensus"] for p in extra["fifo"]])
            for order in POLICIES:
                for which in GROUPS:
                    data = join(z,extra,order,which)
                    rows.append(dict(population=n,policy=arm,seed=int(person),sample=z["sample"],
                                   end=z["end"],**data))
    return rows,used


def summary(rows):
    results = []
    dims = ("population","policy","sample","end","group")
    labels = sorted({tuple(r[k] for k in dims) for r in rows})
    for current in labels:
        data = [r for r in rows if tuple(r[k] for k in dims)==current]
        counts = len({r["seed"] for r in data})
        pairs = {(r["seed"],book) for r in data for book in POLICIES}
        if len(data)!=counts*2 or pairs!={(r["seed"],r["order"]) for r in data}:
            raise ValueError("Missing or repeated accounting convention")
        if not all(row.keys()==data[0].keys() for row in data):
            raise ValueError("Incompatible measurements")
        result = dict(zip(dims,current))
        result.update(seeds=counts)
        for k in data[0]:
            if k not in dims and k not in ("seed","order"):
                values = [r[k] for r in data if r.get(k) is not None]
                result[k] = float(np.mean(values)) if len(values)==len(data) else None
        results.append(result)
    return results


def save(out,rows,used):
    if not rows:
        raise ValueError("No matching histories")
    _atomic_write_json(out.with_suffix(".json"),dict(script=digest(Path(__file__)),windows=used,
                       averages=summary(rows),detail=rows))
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with out.with_suffix(".csv").open("w",encoding="utf-8",newline="") as file:
        table = csv.DictWriter(file,fieldnames=columns,lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",action="append",type=Path,nargs=2,required=True,metavar=("REPORT","CHANNELS"))
    p.add_argument("--out",type=Path,required=True)
    arg = p.parse_args()
    save(arg.out,*collect(arg.pair))
