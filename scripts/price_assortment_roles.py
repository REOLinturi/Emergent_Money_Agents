"""Previous network and welfare groups in fresh deliveries. No simulations, no foresight."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_assortment_delivery import POLICIES, RULES, SEEDS, history
from scripts.price_assortment_summary import categories
from scripts.price_chain_people import POSITIONS

ACCOUNTS = ("living", "fixed", "income", "assets", "production", "skill", "volume")
COHORTS = (*ACCOUNTS, "partners", "breadth")
MEASURES = ("again", "leader", "largest", "top",
            *(f"{k}_{j}" for k in COHORTS for j in ("top", "bottom")))
LEGACY = ("largest","top","again","leader","living_top","living_bottom","income_top",
          "income_bottom","breadth_top","partners_top","assets_top","production_top")


def shares(rows, equal):
    """The denominator is the delivered mass in this role. Never sum deciles across measures."""
    volumes = np.array([r["total"] for r in rows], dtype=float)
    outcomes = np.array([[r[k] for k in MEASURES] for r in rows], dtype=float)
    if (not rows or not np.isfinite(outcomes).all() or not np.isfinite(volumes).all()
            or np.min(volumes) < 0 or np.min(outcomes) < 0
            or np.any(outcomes > volumes[:,None] * (1. + 1.e-9))):
        raise ValueError("Invalid delivered fraction")
    for r in rows:
        bound = r["total"] * (1. + 1.e-9)
        if (any(r[k+"_top"] + r[k+"_bottom"] > bound for k in COHORTS)
                or r["leader"] > r["again"] * (1. + 1.e-9)
                or r["largest"] > r["top"] * (1. + 1.e-9)):
            raise ValueError("Inconsistent deciles or prior roles")
    use = volumes > 0
    out = dict(n=len(rows), observed=int(use.sum()))
    if not use.any():
        return dict(**out, **dict.fromkeys(MEASURES))
    if equal:
        values = (outcomes[use]/volumes[use,None]).mean(axis=0)
    else:
        values = outcomes.sum(axis=0)/volumes.sum()
    return dict(**out, **dict(zip(MEASURES, map(float, values), strict=True)))


def flows(channels, m, old):
    if len(channels) != m:
        raise ValueError("Wrong number of goods")
    for g, row in enumerate(channels):
        who = row["who"]
        if set(who) != set(POSITIONS):
            raise ValueError("Missing or repeated role")
        q = {k:v["total"] for k,v in who.items()}
        expected = row["repeat"]["late"]
        deep = row["repeat"]["strict"]["farm_hub"]["eligible"]
        mid = q["first_relay"]
        if not (0 <= deep <= mid * (1.+1.e-9) and mid <= expected * (1.+1.e-9)):
            raise ValueError(f"Different route depths at g{g}")
        np.testing.assert_allclose(
            [q[k] for k in POSITIONS], [expected, mid, deep, mid, expected, mid], rtol=1.e-9)
    for name, cols in categories(m).items():
        for role in POSITIONS:
            records = [channels[g]["who"][role] for g in cols]
            for equal in (False, True):
                table = shares(records, equal)
                if old is not None and not equal and name in ("all","rare"):
                    for k in LEGACY:
                        y = old[name][f"fresh_{role}_{k}"]
                        if y is None or table[k] is None:
                            if y != table[k]:
                                raise ValueError("Different exclusion of unobserved products")
                        else:
                            np.testing.assert_allclose(table[k], y, rtol=1.e-10, atol=1.e-12)
                yield dict(group=name, position=role, weight="equal" if equal else "units", **table)


def later_rank(career, n=10000):
    """Keep earlier members fixed, track ranks relative to the whole population."""
    any_role = career["any"]["n"]
    if not 0 <= any_role <= n or any_role + career["none"]["n"] != n:
        raise ValueError("Wrong number of people")
    for role, record in career.items():
        count = record["n"]
        if (not 0 <= count <= n or record["positions"] < count or
                (role not in ("any","none") and count > any_role)):
            raise ValueError("Invalid role size")
        result = dict(role=role,n=count,positions=record["positions"])
        for k in ACCOUNTS:
            a = b = change = None
            if count:
                a, b = [record[k+"_"+period]["rank"] for period in ("early","later")]
                if not (0. <= a <= 1. and 0. <= b <= 1.):
                    raise ValueError("Invalid mean rank")
                change = b-a
            result.update({k+"_rank":a, k+"_later":b, k+"_change":change})
        yield result


def compare(results, small, wide):
    paths = [results/k for k in ("price_assortment_summary.json","price_assortment_delivery.json",
                                 "price_distribution.json")]
    meta, report, control = [json.loads(p.read_bytes()) for p in paths]
    if (digest(paths[0]) != report["macro"] or digest(paths[2]) != report["control"]
            or any(digest(Path(p)) != v for p,v in report["inputs"].items())
            or any(digest(Path(__file__).with_name(k)) != v
                   for file in (meta,report) for k,v in file["methods"].items())):
        raise ValueError("Different procedure or incomplete historical evidence")
    groups, careers = [], []
    for m, root in ((30,small),(100,wide)):
        for policy in RULES:
            for seed in SEEDS:
                rec, _, files = history(meta,root/f"{seed}_{policy}",
                                        results/"price_assortment_routes",results,seed,policy,m)
                if any(report["inputs"][f] != v for f,v in files.items()):
                    raise ValueError("Different history from the route study")
                for book in POLICIES:
                    h = dict(goods=m,arm=policy,seed=seed,book=book)
                    old = None
                    if m == 30:
                        old = {r["group"]:r for r in control["detail"] if r["population"]==10000
                               and r["policy"]==policy and r["seed"]==seed and r["order"]==book
                               and r["sample"]==451 and r["end"]==500}
                    groups.extend(dict(**h,**r) for r in flows(rec["channels"][book],m,old))
                    careers.extend(dict(**h,**r) for r in later_rank(rec["routes"][book]["career"]))
    return dict(inputs={p.name:digest(p) for p in paths},
                methods={p:digest(Path(__file__).with_name(p)) for p in
                         (Path(__file__).name,"price_chain_people.py","price_assortment_delivery.py",
                          "price_network_stats.py","observe_price_chains.py")},
                groups=groups, careers=careers)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    p.add_argument("--out",type=Path,required=True)
    opt = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        data = compare(opt.results,opt.narrow,opt.wide)
        with opt.out.with_suffix(".csv").open("w",encoding="utf-8",newline="") as output:
            writer = csv.DictWriter(output,fieldnames=data["groups"][0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data["groups"])
        _atomic_write_json(opt.out.with_suffix(".json"),data)
        print(len(data["groups"]), "positions and", len(data["careers"]), "role checks")
