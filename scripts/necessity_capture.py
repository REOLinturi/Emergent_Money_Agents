"""Hold-out samples for the payment-necessity forecast. No simulated choice is replaced."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.analyze_positions import AGENTS, GOODS, SIZE, counts, transfers, history, last_before
from scripts.mature_capture import as_trades, check_state
from scripts.payment_access import step
from scripts.position_capture import opening
from scripts.run_inventory_pairs import standardization_configs
from scripts.run_stock_comparison import stock_configs


def describe(t, only):
    left, right = transfers(t)
    a, b = t["actor"], t["peer"]
    pair = np.minimum(a, b)*AGENTS + np.maximum(a, b)
    pay = left[~t["inventory"]]
    if len(only) != len(pay):
        raise ValueError("Payment alignment")
    return dict(sent=np.r_[left, right], gross=np.r_[t["y_gross"], t["x_gross"]],
                net=np.r_[t["y_net"], t["x_net"]], pay=pay, critical=counts(pay[only]//AGENTS),
                pair=pair, stock=t["inventory"], actor=a, got=t["x"], gave=t["y"])


def signals(past, initial):
    if len(past) != 5:
        raise ValueError("Need five complete past cycles")
    base = history(past, initial)
    base["critical"] = sum(d["critical"] for d in past)
    if np.any(base["critical"] > base["paid"]) or np.any(base["paid"] > base["count"]):
        raise ValueError("Inconsistent history")
    free = initial["free"].ravel()
    ids = np.flatnonzero(free > 0)
    result = {k:base[k][ids] for k in ("count", "paid", "critical", "breadth", "contacts", "gross")}
    result.update(key=ids, role=initial["role"].ravel()[ids],
                  value=free[ids]*initial["ask"].ravel()[ids],
                  cover=free[ids]/initial["need"].ravel()[ids])
    return result


def observe(e, t, r, day, pairs, flags, free):
    a, b = t["actor"], t["peer"]
    pair = np.minimum(a, b)*AGENTS + np.maximum(a, b)
    # First contact in this interval, including deliveries and the other party's turns.
    paid = np.flatnonzero(~t["inventory"])
    new = np.zeros(len(t), bool)
    new[paid] = last_before(pair, day, pairs, paid) == 0
    ix, slot = np.asarray(e._payment_tags, dtype=int).reshape(-1, 2).T
    if np.any(slot != 0) or len(ix) != len(r["q"]) or t["inventory"][ix].any():
        raise ValueError("Opening balance audit tags")
    for field, column in (("actor","actor"), ("peer","peer"), ("x","x"), ("y","y"),
                          ("q","x_net"), ("gross","y_gross")):
        np.testing.assert_array_equal(r[field], t[column][ix])
    key = a*GOODS+t["y"]
    if np.any(r["removed"] > free[key[ix]]) or np.any(r["removed"] <= 0):
        raise ValueError("Invalid opening balance")
    flags["use"][key[paid]] = True
    block = r["lot_best"] == 0
    if np.any(block & (r["good_best"] > 0)):
        raise ValueError("Alternative with other good")
    flags["none"][key[ix[block]]] = True
    flags["stranger_none"][key[ix[block & new[ix]]]] = True
    flags["tight"][key[ix[block & (r["time"] > r["spare"])]]] = True


def capture(folder, cfg, start):
    rows = (folder/"metrics.jsonl").read_bytes().splitlines()
    e = load_checkpoint(folder/f"state_{start}")
    if e.config != cfg or e.cycle != start:
        raise ValueError("Unexpected checkpoint")
    e._inventory_choice_stride = 1_000_000
    e._payment_access = np.zeros((6, AGENTS, GOODS))
    past = []
    for day in range(1,11):
        if day == 6:
            initial = opening(e.state)
            panel = signals(past, initial)
            pairs = np.zeros(AGENTS**2, np.int8)
            for d in past:
                pairs[d["pair"]] = 1
            del past
            flags = {k:np.zeros(SIZE, bool) for k in ("use","none","stranger_none","tight")}
            # Single frozen opening position per agent and good; no subsequent credits.
            e._payment_picks = {}
            e._payment_access.fill(0.)
            e._payment_access[0] = initial["free"]
        metrics, r = step(e, day+5)
        t = as_trades(e)
        if metrics != json.loads(rows[start+day-1]) or len(t) != metrics["accepted_trade_count"]:
            raise ValueError(f"Different replay at {e.cycle}")
        if day <= 5:
            paid = ~t["inventory"]
            for field, column in (("actor","actor"), ("peer","peer"), ("x","x"), ("y","y"),
                                  ("q","x_net"), ("gross","y_gross")):
                np.testing.assert_array_equal(r[field], t[column][paid])
            past.append(describe(t, r["good_best"] == 0))
        elif day <= 8:
            observe(e, t, r, day, pairs, flags, initial["free"].ravel())
    if start == 490:
        check_state(e, folder)
    panel.update({k:v[panel["key"]] for k,v in flags.items()})
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--starts", type=int, nargs="+", default=[490,300,150,40])
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cfgs = standardization_configs()
    manifest = json.loads((args.root/"experiment.json").read_bytes())
    build = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    if build != manifest["native_sha256"] or stock_configs(manifest["configs"]) != {k: asdict(c) for k,c in cfgs.items()}:
        raise ValueError("Different research build or configs")
    _worker_setup(8)
    with AwakeGuard():
        for start in args.starts:
            for name,cfg in cfgs.items():
                folder = args.root/name
                log = hashlib.sha256((folder/"metrics.jsonl").read_bytes()).hexdigest()
                dest = args.out/f"{name}_{start+6}.npz"
                if dest.exists():
                    with np.load(dest) as f:
                        if f["native"] != build or f["log"] != log or f["day"] != start+6 or f["arm"] != name:
                            raise ValueError("Incompatible capture")
                    continue
                panel = capture(folder, cfg, start)
                tmp = dest.with_suffix(".tmp.npz")
                np.savez(tmp, **panel, native=build, log=log, day=start+6, arm=name)
                tmp.replace(dest)
                print(name, start+6, len(panel["key"]), int(panel["none"].sum()), flush=True)


if __name__ == "__main__":
    main()
