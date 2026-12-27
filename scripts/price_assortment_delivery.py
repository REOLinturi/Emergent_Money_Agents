"""Cross-catalogue delivery, aggregation and network reach, on 451-500 consumption only."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_summary import categories, ratio
from scripts.price_assortment_routes import SCRIPTS, reference
from scripts.price_chain_events import POLICIES
from scripts.price_chain_repeats import CHANNELS
from scripts.price_chain_summary import reduce_goods
from scripts.price_chain_indices import MEASURES, weight_sets
from scripts.price_distribution_report import COLLECTION, recurrence
from scripts.price_matched_scale import SEEDS, POLICIES as RULES
from scripts.price_supplier_routes import CLASSES, group_rates

FLOW = (*MEASURES, "one","two","any_payment","relay_payment","mixed_split_no_payment",
        "farm_hub_no_pay","collector_wholesale_no_pay","full_no_payment","top_share")
USES = ("own","unknown","returned","unresolved","mediated_of_all","not_linked_of_all",
        "at_least_1","at_least_2","at_least_3","at_least_4")
REACH = ("top_reach","reach_material_top","reach_distant_material_top","reach_major_top",
         "reach_distant_major_top","origin_eff","origin_count","production_top","effective")


def history(data, folder, root, old, s, rule, m):
    window = f"{s}_{rule}_300_150_50.json"
    if m == 30:
        sub = "deep10" if s == 2129 else "deep10b"
        chain = old/("price_chains_"+sub)/window
        extra = old/("price_channels_"+sub)/window
        witness = old/"price_joint"/f"10000_{s}_{rule}.json"
        origins = old/"price_suppliers"/witness.name
        a,b,j,d = [json.loads(p.read_bytes()) for p in (chain,extra,witness,origins)]
        if (b["reference"] != digest(chain) or j["identifier"]["channel"] != digest(extra)
                or d["identifier"]["channel"] != digest(extra) or j["verification"] != a["verification"]
                or a["binary"] != data["native"] or b["dimensions"] != [10000,m,100]
                or a["source"] != folder.as_posix() or a["sample"]!=451 or a["end"]!=500):
            raise ValueError("Incompatible original evidence")
        head = a["checkpoint"]
        rec = dict(routes=a, channels=b, joint=j["goods"], suppliers=d["results"], bounds=b["bounds"])
        paths = (chain,extra,witness,origins)
    else:
        file = root/f"{m}_{s}_{rule}.json"
        rec = json.loads(file.read_bytes())
        st = rec["inputs"]
        gate = root/"30_2129_buffer-hold.json"
        if (st["source"]!=folder.as_posix() or st["history"]!=digest(folder/"complete.json")
                or st["native"]!=data["native"] or st["dimensions"]!=[10000,m,100]
                or st["scripts"]!={k:digest(Path(__file__).with_name(k)) for k in SCRIPTS}
                or st["gate"]!=digest(gate)):
            raise ValueError("Unmatched large catalogue")
        check = json.loads(gate.read_bytes())
        if (check["compatibility"] != reference(check,old) or
                any(st[k]!=check["inputs"][k] for k in ("native","scripts","executables"))):
            raise ValueError("Invalid history gate")
        head = st["start"]["npz"]
        paths = (file,gate)
    a = rec["routes"]
    controls = data["pairs"][rule][str(s)][str(m)]
    if (controls["source"] != folder.as_posix() or controls["meta"] != digest(folder/"complete.json")
            or a["end_state"]!="matched" or a["matched_cycles"]!=200 or len(rec["joint"])!=m):
        raise ValueError("Unverified trajectory")
    point = folder/"state_300"/"checkpoint_latest.npz"
    if digest(point) != head:
        raise ValueError("Mismatched price date")
    with np.load(point) as z:
        cost = z["state__market__average_price"].astype(float)
        base = z["state__base_need"]
        if (base.shape!=(10000,m) or not np.array_equal(base[0],np.arange(1,m+1)**2)
                or not np.all(base==base[0]) or cost.shape!=(m,)):
            raise ValueError("Unexpected benchmark basket")
    for book in POLICIES:
        if ([r["good"] for r in a[book]["all"]] != list(range(m))
                or len(rec["channels"][book])!=m or len(rec["suppliers"][book])!=m):
            raise ValueError("Missing or repeated product")
    return rec,cost,{p.as_posix():digest(p) for p in paths}


def product(raw, detail, index, proof, activity):
    row = reduce_goods([raw])
    use = row["consumed"]
    q = row["traced"]
    if min(use,q)<=0:
        raise ValueError("No external deliveries for product")
    np.testing.assert_allclose([detail["observed"],proof["all"][index]],[q,use],rtol=1.e-9)
    src = row["sources"]
    result = dict(good=index,traced=q,total=use,own=src["own"]+src["own_shelf"],
                  unknown=src["unknown"],returned=src["loop"],unresolved=src["unresolved_long"],
                  origin_count=raw["origin"]["origins"],origin_eff=raw["origin"]["effective"],
                  top_reach=detail["reach"]["reached"],top_share=detail["reach"]["share"]/q,
                  production_top=activity["top"][index],effective=activity["effective"][index])
    for name in ("material","distant_material","major","distant_major"):
        result["reach_"+name+"_top"] = detail["reach_detail"][name]["top"]
    for k in ("one","two","three_plus","not_linked","any_intermediary","mixed_split",
              "mixed_split_no_payment","any_payment","relay_payment"):
        result[k] = row["routes"][k]
    result.update({k:row["strict"][k] for k in ("full","full_no_payment","combined")})
    result["channel_collector"] = detail["strict"]["collector"]/q
    for k in COLLECTION:
        result[k] = detail["collection"][k]/q
        result["relaxed_"+k] = detail["relaxed"][k]/q
    for k in ("any_intermediary","not_linked"):
        result[("mediated" if k=="any_intermediary" else k)+"_of_all"] = result[k]*q/use
    for level,v in enumerate(proof["forced"],1):
        result[f"at_least_{level}"] = v[index]/use
    ratios = np.array([result[k] for k in FLOW+USES])
    if not np.isfinite(ratios).all() or np.min(ratios)<-1.e-9 or np.max(ratios)>1+1.e-9:
        raise ValueError("Invalid product accounting")
    np.testing.assert_allclose(result["any_intermediary"],
                               sum(result[k] for k in ("one","two","three_plus")),atol=1.e-9)
    if (result["not_linked"] > result["any_intermediary"]+1.e-8
            or result["at_least_2"] > result["mediated_of_all"] + result["returned"]
                + result["unresolved"] + result["unknown"] + 1.e-7):
        raise ValueError("Contradictory link or physical bounds")
    return result


def pooled(rows, prices, shared):
    m = len(rows)
    base = np.arange(1,m+1,dtype=float)**2
    groups = {g:{} for g in categories(m)}
    for reference, names in (("traced", FLOW),("total",USES)):
        mass = weight_sets([r[reference] for r in rows],prices,shared,base)
        values = np.asarray([[r[k] for k in names] for r in rows],float)
        for group, cols in categories(m).items():
            for kind, v in mass.items():
                target = groups[group].setdefault(kind,{})
                z = v[cols]
                target.update(zip(names, ((z/z.sum()) @ values[cols,:]).tolist(), strict=True))
                target[reference+"_weight"] = float(z.sum()/v.sum())
    for name, cols in categories(m).items():
        groups[name]["equal"].update({k:float(np.mean([rows[j][k] for j in cols])) for k in REACH})
    return groups


def joint_counts(goods):
    out = {}
    for key,indices in categories(len(goods)).items():
        out[key] = {}
        for role in CHANNELS:
            records = [goods[g][role]["counts"] for g in indices]
            counts = {scope:{k:sum(r[scope][k] for r in records) for k in records[0][scope]}
                      for scope in records[0]}
            for scope,v in counts.items():
                if not (v["two_producers"] <= v["two_sellers"] <= v["count"]
                        and v["links"] <= v["count"] <= counts["shared"]["count"]):
                    raise ValueError(f"{scope}: wrong directional counts")
            out[key][role] = counts
    return out


def evaluate(raw,price,common_cost,m):
    views = {}
    for order in POLICIES:
        route = raw["routes"]
        extra = raw["channels"][order]
        rows = [product(r,extra[g],g,raw["bounds"],route["output"])
                for g,r in enumerate(route[order]["all"])]
        groups = pooled(rows,price,common_cost)
        for group, cols in categories(m).items():
            subset = [extra[j] for j in cols]
            items = [raw["suppliers"][order][j] for j in cols]
            groups[group]["repeat"] = recurrence(subset)
            groups[group]["supply"] = {c:group_rates([r[c] for r in items]) for c in (*CLASSES,"all")}
        views[order] = dict(groups=groups,goods=rows)
    return dict(books=views,joint=joint_counts(raw["joint"]),
                settled=route["settled"],proposed=route["proposed"],trace=route["verification"])


def validate_control(info, reference, seed, rule):
    selected = [r for r in reference["detail"] if r["population"]==10000 and r["policy"]==rule
                and r["seed"]==seed and r["sample"]==451 and r["end"]==500]
    for book in POLICIES:
        subset = [r for r in selected if r["order"]==book]
        original = {r["group"]:r for r in subset}
        if len(subset)!=len(original):
            raise ValueError("Nonunique previous sample")
        stats = info["books"][book]
        for g, row in enumerate(stats["goods"]):
            before = original[f"g{g}"]
            keys = FLOW + tuple(k for k in USES if k!="unresolved") + REACH
            np.testing.assert_allclose([row[k] for k in keys],[before[k] for k in keys],rtol=1.e-9,atol=1.e-10)
        for group in ("all","rare"):
            before = original[group]
            after = stats["groups"][group]
            keys = FLOW + tuple(k for k in USES if k!="unresolved")
            keys = [k for k in keys if k!="top_share"]
            np.testing.assert_allclose([after["units"][k] for k in keys],[before[k] for k in keys],
                                       rtol=1.e-9,atol=1.e-10)
            if any(before[k] != v for k,v in after["repeat"].items()):
                raise ValueError("Different recurrent ties")


def run(args):
    control = json.loads((args.old/"price_distribution.json").read_bytes())
    meta = json.loads(args.macro.read_bytes())
    files, results, table = {}, {}, []
    for m,folder in ((30,args.narrow),(100,args.wide)):
        for s in SEEDS:
            readings = {}
            for policy in RULES:
                rec, prices, hashes = history(meta,folder/f"{s}_{policy}",args.root,args.old,s,policy,m)
                readings[policy] = rec, prices
                files.update(hashes)
            common_cost = np.sqrt(readings[RULES[0]][1]*readings[RULES[1]][1])
            for rule,(rec,price) in readings.items():
                d = evaluate(rec,price,common_cost,m)
                if m == 30:
                    validate_control(d,control,s,rule)
                results.setdefault(rule,{}).setdefault(str(s),{})[str(m)] = d
                for book, view in d["books"].items():
                    for group, group_data in view["groups"].items():
                        for kind in ("units","equal","cost","common_cost","common_basket"):
                            table.append(dict(goods=m,seed=s,rule=rule,order=book,group=group,weight=kind,
                                              **{k:group_data[kind][k] for k in (*FLOW,*USES)}))
    inputs = {p:digest(Path(__file__).with_name(p)) for p in
              ("price_chain_indices.py","price_assortment_summary.py","price_distribution_report.py",
               "price_assortment_routes.py","price_chain_summary.py","price_supplier_routes.py",
               Path(__file__).name)}
    _atomic_write_json(args.out.with_suffix(".json"),
                       dict(inputs=files, control=digest(args.old/"price_distribution.json"),
                            macro=digest(args.macro), methods=inputs, results=results))
    with args.out.with_suffix(".csv").open("w",encoding="utf-8",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(table[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print("Verified",len(table),"weightings",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--macro",type=Path,default=Path("experiment_results/price_assortment_summary.json"))
    p.add_argument("--root",type=Path,default=Path("experiment_results/price_assortment_routes"))
    p.add_argument("--old",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    opts = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(opts)
