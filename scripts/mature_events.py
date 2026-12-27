"""Event study of all agents, including no inventory purchase after payment."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .mature_capture import BEGIN, END, FIRST, LAST, SEEDS
    from .analyze_inventory_choices import GOODS, SIZE
    from .analyze_mature_payments import balance
else:
    from mature_capture import BEGIN, END, FIRST, LAST, SEEDS
    from analyze_inventory_choices import GOODS, SIZE
    from analyze_mature_payments import balance


def events(path):
    history, cohort = {}, []
    for day in range(BEGIN, END+1):
        with np.load(path/f"trade_{day}.npz") as f:
            trades = f["trades"]
            paid, bought = trades[~trades["inventory"]], trades[trades["inventory"]]
            keys = paid["actor"]*GOODS+paid["y"]
            count = np.bincount(keys, minlength=SIZE)
            purchases = np.bincount(bought["actor"]*GOODS+bought["x"],
                                    weights=bought["x_net"], minlength=SIZE)
            history[day] = dict(stock=f["stock"].ravel(), buys=purchases, payments=count,
                                unique=np.bincount(keys[f["good_none"]], minlength=SIZE),
                                added=np.bincount(keys[f["lot_none"]], minlength=SIZE),
                                amount=np.bincount(keys, weights=paid["y_gross"], minlength=SIZE))
        n = day-3
        if n < FIRST:
            continue
        # The actor's consumption phase precedes own inventory purchases on n.
        current = history[n]
        key = np.flatnonzero(current["payments"] == 1)
        batch = dict(key=key, cycle=np.full_like(key, n), good=key % GOODS,
                     amount=current["amount"][key], stock=history[n-1]["stock"][key],
                     past=sum(history[k]["payments"][key] for k in range(n-5, n)),
                     unique=current["unique"][key] > 0, added=current["added"][key] > 0)
        for k in range(-3,4):
            batch[f"buy{k}"] = history[n+k]["buys"][key] > 0
        batch["pre"] = sum(batch[f"buy{i}"].astype(float) for i in (-3,-2,-1))/3
        batch["after"] = sum(batch[f"buy{i}"].astype(float) for i in (1,2,3))/3
        batch["new_use"] = sum(history[k]["payments"][key] for k in range(n+1,n+4)) > 0
        batch["new_binding"] = sum(history[k]["unique"][key] for k in range(n+1,n+4)) > 0
        batch["buy_units"] = current["buys"][key]/batch["amount"]
        cohort.append(batch)
        del history[n-5]
    return {k: np.concatenate([c[k] for c in cohort]) for k in cohort[0]}


def analyze(d):
    level = lambda x: np.floor(np.log2(np.maximum(1e-8, x)))
    result = {}
    fields = [f"buy{i}" for i in range(-3, 4)] + ["pre", "after", "new_use", "new_binding"]
    for group, mask in (("rare", d["good"] < 8), ("common", d["good"] >= 8), ("g0", d["good"] == 0)):
        rows = result[group] = dict(n=int(mask.sum()), unique=int(d["unique"][mask].sum()),
                                    added=int(d["added"][mask].sum()))
        for label, keys in [("actor", [d["key"]]),
                            ("size", [d["key"], level(d["amount"]), level(d["stock"])]),
                            ("prior", [d["key"], level(d["amount"]), level(d["stock"]),
                                       level(1+d["past"])]),
                            ("age", [d["key"], level(d["amount"]), level(d["stock"]),
                                     (d["cycle"]-FIRST)//20])]:
            for measure in ("unique", "added"):
                rows[label+"_"+measure] = balance(d, mask, keys, d[measure], fields)
    return result


if __name__ == "__main__":
    from emergent_money.agent_wave_probe import _worker_setup
    from emergent_money.power_guard import AwakeGuard
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        result = {}
        for seed in SEEDS:
            data = events(args.root/f"{seed}_inventory_bid")
            result[seed] = analyze(data)
            print(seed, result[seed]["rare"]["n"], flush=True)
        args.out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
