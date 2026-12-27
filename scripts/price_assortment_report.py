"""Join the signed catalogue study and the two independent observer reports."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_view import build, embed, select
from scripts.price_assortment_summary import SEEDS, POLICIES, categories
from scripts.price_chain_events import POLICIES as BOOKS
from scripts.price_collection_prediction import ROLES
from scripts.price_chain_people import POSITIONS

DEPTH = ("depth", "share", "conditional", "recurrent", "recurrent_mass", "familiar", "goods_with_role")
POSITION = ("n", "observed", "again", "partners_top", "partners_bottom", "living_top", "living_bottom",
            "breadth_top", "income_top", "assets_top", "production_top", "volume_top", "skill_top")


def fresh(panels, label, tasks, columns):
    """Anchor a unique row to each experiment, physical book, group, task and weight."""
    index = {}
    for p in panels:
        main = f'{p["seed"]}_{p["arm"]}', str(p["goods"]), p["book"], p["group"], p["weight"], p[label]
        if main in index:
            raise ValueError(f"Repeated {label} result")
        if label == "role":
            if (p["conditional"] is None) != (p["depth"] == 0) or (p["recurrent"] is None) != (p["share"] == 0):
                raise ValueError("Missing or fabricated conditional rate")
            np.testing.assert_allclose([p["depth"]*(p["conditional"] or 0.),p["share"]*(p["recurrent"] or 0.)],
                                       [p["share"],p["recurrent_mass"]],rtol=0.,atol=1.e-10)
        if label == "position" and ((p["again"] is None) != (p["observed"] == 0)
                                   or not 0 <= p["observed"] <= p["n"]):
            raise ValueError("Unobserved role given a share")
        index[main] = select(p,columns)
    expected = {(f"{s}_{r}",str(m),b,g,w,k)
                for s in SEEDS for r in POLICIES for m in (30,100)
                for b in BOOKS for g in categories(m) for w in ("units","equal") for k in tasks}
    if set(index) != expected:
        raise ValueError(f"Incomplete or unrecognized {label} panel")
    return index


def basket(panel, summary, m):
    if (len(panel["rows"]) != 400 or list(map(int,sorted(panel["checks"])))!=[150,300,450,500] or
            any(row["people"]!=10000 or row["max_relative"]>1.e-6 for row in panel["checks"].values())):
        raise ValueError("Missing direct basket checks")
    w = panel["windows"]["401-500"]
    np.testing.assert_allclose([w["plan"]-w["full"],w["full"]-w["fixed"]],[w["mix"],w["unfilled"]],
                               rtol=0.,atol=1.e-10)
    np.testing.assert_allclose([w["living"],w["fixed"]],
                               [summary["living_standard_median"],summary["fixed_basket_living_standard_median"]],
                               rtol=2.e-6)
    if len(w["low"])!=m or sum(w["low"])!=100 or min(w["low"])<0:
        raise ValueError("Missing limiting products")
    item = select(w,("plan","living","full","fixed","factor","max_factor","over_1pct","unfilled"))
    return dict(**item, low=int(np.argmax(w["low"])), days=int(max(w["low"])))


ACCESS = ("opportunity", "random", "arrived_three", "sent_three", "forward_three",
          "forward_effective", "tce_direct", "tce_one", "tce_two", "tce_long",
          "tce_load_pooled", "tce_load_other", "products_pooled", "products_other")


def supply(states, m):
    """Distinguish one complete list from the average incidence across product lines."""
    index = {}
    for snap in states:
        when = snap["period"]
        if when in index:
            raise ValueError("Duplicate market state")
        everyone = {r["kind"]: r for r in snap["contacts"] if r["group"]=="all"}
        kinds = {"producers","makers","merchants","both","any"}
        if set(everyone)!=kinds:
            raise ValueError("Missing contact category")
        full = everyone["makers"]
        combined = everyone["both"]
        row = dict(missing=full["missing"], complete=full["complete"],
                   combined=combined["missing"], reached=combined["complete"],
                   any=everyone["any"]["missing"])
        mix = {key:np.full(m,np.nan) for key in ("one","three","random1","random3")}
        seen = set()
        for r in snap["products"]:
            j = r["good"]
            if r["kind"]!="makers":
                continue
            if j in seen or not 0<=j<m:
                raise ValueError("Duplicate or unknown product")
            seen.add(j)
            for key, q in mix.items():
                q[j]=r[key]
        if (len(seen)!=m or any(not np.all((0<=z)&(z<=1)) for z in mix.values())
                or np.any(mix["one"]<mix["three"]) or np.any(mix["random1"]<mix["random3"])):
            raise ValueError("Missing or inconsistent coverage")
        np.testing.assert_allclose([m-mix["one"].sum(),row["missing"]-row["combined"]],
                                   [row["missing"],combined["trader_only"]],rtol=0.,atol=1.e-9)
        row["products"] = {name:{key:float(q[cols].mean()) for key,q in mix.items()}
                           for name,cols in categories(m).items()}
        index[when] = row
    if set(index)!={300,450,500}:
        raise ValueError("Missing market state")
    return index


def routes(panels):
    index = {}
    for p in panels:
        key = f'{p["seed"]}_{p["arm"]}', str(p["goods"]), p["book"], p["group"], p["weight"]
        if key in index:
            raise ValueError("Duplicate flow measurement")
        if not (0 <= p["forward_effective"] <= p["forward_three"] <= p["sent_three"]
                <= p["arrived_three"] <= 1):
            raise ValueError("Reversed flow nesting")
        for a,b in (("tce_load_pooled","products_pooled"),("tce_load_other","products_other")):
            if (p[a] is None)!=(p[b]==0):
                raise ValueError("Missing second shipment")
        index[key] = select(p,ACCESS)
    expected={(f"{s}_{r}",str(m),b,g,w) for s in SEEDS for r in POLICIES for m in (30,100)
              for b in BOOKS for g in categories(m) for w in ("units","equal")}
    if set(index)!=expected:
        raise ValueError("Missing delivery record")
    return index


def add_evidence(root, result):
    inputs = {}
    for kind in ("baskets","depth","roles","access"):
        source = root/f"price_assortment_{kind}.json"
        data = inputs[kind] = json.loads(source.read_bytes())
        result["meta"][kind] = digest(source)
        if kind == "baskets":
            if (data["macro"] != result["meta"]["macro"]
                    or data["script"] != digest(Path(__file__).with_name("price_assortment_baskets.py"))):
                raise ValueError("Different basket results")
        else:
            if (any(data["inputs"][f"price_assortment_{k}.json"] != result["meta"][j]
                    for k,j in (("summary","macro"),("delivery","delivery"))) or
                    any(digest(root/k)!=h for k,h in data["inputs"].items()) or
                    any(digest(Path(__file__).with_name(k))!=h
                        for k,h in data[{"depth":"scripts","roles":"methods","access":"sources"}[kind]].items())):
                raise ValueError(f"Incompatible {kind} analysis")
    for name,pair in result["pairs"].items():
        seed,policy = name.split("_")
        for size,side in pair.items():
            raw = inputs["baskets"]["pairs"][policy][seed][size]
            side["basket"] = basket(raw,side["summary"],int(size))
            side["supply"] = supply(inputs["access"]["pairs"][policy][seed][size]["states"],int(size))
    install(result, inputs["depth"]["panels"], inputs["roles"]["groups"], inputs["access"]["delivery"])
    result["meta"]["report"] = digest(Path(__file__))
    return result


def install(result, panels, groups, delivery):
    depths = fresh(panels,"role",ROLES,DEPTH)
    positions = fresh(groups,"position",POSITIONS,POSITION)
    access = routes(delivery)
    for name,pair in result["pairs"].items():
        for size,side in pair.items():
            for order,book in side["books"].items():
                for group,rec in book["groups"].items():
                    rec["fresh"] = {}
                    for mode in ("units","equal"):
                        head = name,size,order,group,mode
                        rec["fresh"][mode] = dict(
                            access=access[head],
                            depths={k:depths[(*head,k)] for k in ROLES},
                            positions={k:positions[(*head,k)] for k in POSITIONS})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    opts = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        template = Path(__file__).with_name("price_assortment_view.html")
        data = add_evidence(opts.results,build(opts.results,opts.narrow,opts.wide))
        from scripts.price_assortment_chronology import refresh
        refresh(opts.results, opts.narrow, opts.wide, data, install)
        data["meta"]["template"] = digest(template)
        target = opts.results/"price_assortment.html"
        target.write_text(embed(template.read_text(encoding="utf-8"),data),encoding="utf-8")
        print(target,len(data["pairs"]),"verified pairs, including planned baskets and fresh routes")
