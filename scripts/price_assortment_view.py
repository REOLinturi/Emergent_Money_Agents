"""Make one self-contained 10k comparison. No access to agents or performance runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.continue_price_network import schedule
from scripts.price_assortment_summary import SEEDS, POLICIES, categories
from scripts.price_chain_events import POLICIES as BOOKS
from scripts.price_chain_repeats import CHANNELS

PRODUCT = ("share","focus","active","effective","merchant_count","payment_share",
           "value_share","diverse_if_used","breadth","losses_per_use","stock_per_use")
ROUTES = ("any_intermediary","not_linked","farm_hub","collector_wholesale","full","three_plus",
          "one","two","mixed_split","farm_hub_no_pay","collector_wholesale_no_pay",
          "relaxed_farm_hub","relaxed_collector_wholesale","unknown","returned","unresolved",
          "own","mediated_of_all","at_least_2","top_share")
SUPPLIERS = ("delivered_rate","traced_share","onward_share","farm_hub_share",
             "collector_wholesale_share","onward_share_equal")
SERIES = ("living_standard_mean","living_standard_median","living_standard_p10",
          "fixed_basket_living_standard_median","living_standard_gini")
WEIGHTS = ("units","equal","cost","common_cost","common_basket")


def select(row, keys):
    return {k:row[k] for k in keys}


def top_frequencies(top, output, population=10_000):
    """Count recorded leaders, not all producers or the biggest seller."""
    if (top.ndim != 2 or top.shape != output.shape or top.dtype.kind not in "iu"
            or np.any((top < 0) | (top >= population))
            or not np.isfinite(output).all() or np.any(output < 0)):
        raise ValueError("Invalid production leadership series")
    result = []
    for ids, qty in zip(top.T, output.T, strict=True):
        present = qty > 0
        retained = ids[present]
        pairs = present[1:] & present[:-1]
        _, counts = np.unique(retained, return_counts=True)
        result.append(dict(
            lead_days=int(present.sum()), lead_people=len(counts),
            lead_frequency=float(counts.max()/len(retained)) if counts.size else None,
            lead_continuity=float(np.mean(ids[1:][pairs] == ids[:-1][pairs])) if pairs.any() else None,
        ))
    return result


def chart(folder, meta, route, m):
    if (meta["source"]!=folder.as_posix() or digest(folder/"complete.json")!=meta["meta"]
            or digest(folder/"trial.json")!=meta["settings"] or meta["goods"]!=m):
        raise ValueError("Wrong trace for report")
    header = json.loads((folder/"complete.json").read_bytes())
    rows = []
    for stop in schedule(0,500):
        f = folder/f"rows_{stop}.json"
        if digest(f)!=header["blocks"][str(stop)][f.name]:
            raise ValueError("Stale block")
        rows.extend(json.loads(f.read_bytes()))
    if ([e["cycle"] for e in rows]!=list(range(1,501)) or
            sum(r["prices"]["trades"] for r in rows)!=meta["settled"] or
            sum(r["prices"]["trades"] for r in rows[300:])!=route["settled"]):
        raise ValueError("Missing or repeated accounts")
    chart = {}
    for k in SERIES:
        v = np.asarray([r["metrics"][k] for r in rows],dtype=float)
        if not np.isfinite(v).all() or np.any(v<0):
            raise ValueError("Invalid living standard or inequality")
        np.testing.assert_allclose(v[-100:].mean(),meta["summary"]["401-500"][k],rtol=1.e-9)
        chart[k] = v.reshape(-1,10).mean(axis=1).tolist()
    top = np.asarray([r["products"]["top"] for r in rows[-50:]])
    output = np.asarray([r["products"]["output"] for r in rows[-50:]],dtype=float)
    if top.shape != (50,m):
        raise ValueError("Incomplete 451-500 leader history")
    return chart, top_frequencies(top, output)


def summary(meta, route, m):
    period = meta["products"]["451-500"]
    if len(period["goods"])!=m or len(route["joint"])!=len(categories(m)):
        raise ValueError("Missing product or group")
    result = dict(summary=meta["summary"]["401-500"],events=meta["phases"]["10_0"],
                  goods=[select(g,PRODUCT) for g in period["goods"]],groups=period["groups"],
                  leaders=period["payments"],books={},joint=route["joint"])
    for book in BOOKS:
        ref = route["books"][book]
        if [r["good"] for r in ref["goods"]] != list(range(m)):
            raise ValueError("Changed product order")
        values = dict(goods=[select(r, (*ROUTES, "origin_eff", "top_reach",
                                        "reach_distant_material_top")) for r in ref["goods"]])
        values["groups"] = {}
        for label in categories(m):
            g = ref["groups"][label]
            subset = {k:select(g[k],ROUTES) for k in WEIGHTS}
            subset["supply"] = {k:select(r,SUPPLIERS) for k,r in g["supply"].items()}
            subset["repeat"] = {k:g["repeat"]["repeat_strict_"+k+"_regular_links"] for k in CHANNELS}
            values["groups"][label] = subset
        result["books"][book] = values
    return result


def households(meta, values):
    w = values["windows"]["401-500"]
    if (values["history"] != meta["meta"] or values["manifest"] != meta["settings"]
            or (w["days"],w["n"]) != (100,10_000)):
        raise ValueError("Wrong individual accounts")
    totals = meta["summary"]["401-500"]
    pop,b = w["indicators"],w["balances"]
    np.testing.assert_allclose(
        [totals["living_standard_gini"],totals["person_mean"]],
        [b["day"]["living"],pop["living"]["median"]],rtol=1.e-6,atol=2.e-8)
    return dict(plan=b["day"]["target"],actual=b["day"]["living"],short=b["short"],
                deep=b["deep"],mean_target=pop["target"]["mean"],moving=b["turnover"],
                bottom=w["changes"]["bottom"]["up"],top=w["changes"]["top"]["up"],
                negative=pop["income"]["negative"],
                retention=w["halves"]["living"]["retained_top"],
                **{k:pop[k]["gini"] for k in ("living","fixed","target","production","assets","spending","income")})


def limits(row, meta, focus, persistence, native):
    stamp = focus["inputs"]
    if (stamp["history"] != meta["meta"] or stamp["source"] != meta["source"]
            or stamp["native"] != native or focus["persistence"] != persistence
            or len(focus["observed"]["results"]["actual"])!=len(row["goods"])
            or any(digest(Path(__file__).with_name(k)) != v for k,v in stamp["scripts"].items())):
        raise ValueError("Mismatched leader records")
    for g, item in enumerate(row["goods"]):
        data = focus["observed"]["results"]["actual"][g]
        if data["good"] != g:
            raise ValueError("Reordered producer evidence")
        np.testing.assert_allclose([data["market_share"],data["time_share"]],
                                   [item["share"],item["focus"]],rtol=2.e-7,atol=1.e-10)
        item.update(persistence[g])
        item.update(select(data,("cause_limited_space","cause_limited_time","cause_no_room",
                                 "cause_no_time","cause_low_ask","cause_lost_priority","cause_other_skill")))
        item["fastest_focus"] = focus["observed"]["results"]["fastest"][g]["time_share"]
        item["fastest_share"] = focus["observed"]["results"]["fastest"][g]["market_share"]


def decision_panel(measurement, rule):
    account = measurement["observed"]["budgets"]
    if (account["turns"],account["n"],account["days"]) != (500_000,10_000,50):
        raise ValueError("Incomplete decision sample")
    result = account["groups"]["all"]
    actual = "a" if rule=="buffer-hold" else "v"
    for k in ("up","down","same"):
        if result["actual_"+k]!=result[actual+"_"+k]:
            raise ValueError("Wrong decision history")
    return select(result,("replacement","uncovered","blocked","stocked","effective_block",
                          "funded_miss","actual_up","a_up","p_up","v_up","actual_down",
                          "cut_to_hold","hold_to_up","up_to_hold","extra_with_T","lost_with_T"))


def build(root, small, wide):
    macro = root/"price_assortment_summary.json"
    delivery = root/"price_assortment_delivery.json"
    a,b = [json.loads(p.read_bytes()) for p in (macro,delivery)]
    if b["macro"] != digest(macro) or any(
            digest(Path(__file__).with_name(k)) != v for f in (a,b) for k,v in f["methods"].items()):
        raise ValueError("Changed trajectory or analysis")
    if any(digest(Path(f))!=h for f,h in b["inputs"].items()):
        raise ValueError("Missing route evidence")
    accounts = root/"price_assortment_households.json"
    h = json.loads(accounts.read_bytes())
    if (a["native"]!=h["native"]
            or any(digest(Path(__file__).with_name(k)) != v for k,v in h["scripts"].items())):
        raise ValueError("Incompatible personal account method")
    hashes = dict(macro=digest(macro),delivery=digest(delivery),households=digest(accounts))
    data = {}
    for seed in SEEDS:
        for rule in POLICIES:
            name = f"{seed}_{rule}"
            series = {}
            for m, runs in [(30,small),(100,wide)]:
                meta = a["pairs"][rule][str(seed)][str(m)]
                route = b["results"][rule][str(seed)][str(m)]
                row = summary(meta,route,m)
                row["trend"], persistence = chart(runs/name,meta,route,m)
                row["people"] = households(meta,h["pairs"][rule][str(seed)][str(m)])
                focus = root/"price_assortment_focus"/f"{m}_{name}.json"
                hashes[focus.stem] = digest(focus)
                measurement = json.loads(focus.read_bytes())
                limits(row,meta,measurement,persistence,a["native"])
                row["decision"] = decision_panel(measurement,rule)
                series[str(m)] = row
            data[name] = series
    return dict(pairs=data,meta=hashes)


def embed(template,data):
    if template.count("__PRICE_EVIDENCE__") != 1:
        raise ValueError("Wrong template")
    payload = json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(",",":"))
    return template.replace("__PRICE_EVIDENCE__",payload.replace("<",r"\u003c"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    opts = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
        payload = build(opts.results,opts.narrow,opts.wide)
        target = opts.results/"price_assortment.html"
        target.write_text(embed(template,payload),encoding="utf-8")
        print(target,len(payload["pairs"]),"verified pairs")
