"""Audit consumption payments from four archived states, without changing any run."""
import argparse
from collections import deque
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.mature_capture import as_trades, check_state
from scripts.payment_access import step
from scripts.run_inventory_pairs import standardization_configs
from scripts.run_stock_comparison import stock_configs
from scripts.transparency_trial import observe, history

STARTS = (490, 40, 150, 300)


def totals(r, t, known, media):
    pay = t[~t["inventory"]]
    for k, col in zip(("actor", "peer", "x", "y", "q", "gross"),
                      ("actor", "peer", "x", "y", "x_net", "y_gross"), strict=True):
        np.testing.assert_array_equal(r[k], pay[col])
    a, b, y = [pay[k] for k in ("actor", "peer", "y")]
    pair = np.minimum(t["actor"], t["peer"])*len(known)+np.maximum(t["actor"], t["peer"])
    first = np.zeros(len(pair), bool)
    first[np.unique(pair, return_index=True)[1]] = True
    new = ~known[a, b] & first[~t["inventory"]]
    broad = media[a, y]
    loss = 1 - pay["y_net"]/pay["y_gross"]
    only = r["good_best"] == 0
    lot = r["lot_best"] == 0
    def counts(values=None):
        data = np.bincount(y, weights=values, minlength=30)
        return (data if values is not None and values.dtype.kind == "f" else data.astype(int)).tolist()
    return dict(n=counts(), unique=counts(only), recent_unique=counts(lot),
                broad=counts(broad), broad_unique=counts(broad & only),
                new=counts(new), new_unique=counts(new & only),
                new_broad=counts(new & broad), new_broad_unique=counts(new & broad & only),
                work=counts(r["time"]), unique_work=counts(r["time"]*only),
                loss=counts(loss), new_loss=counts(loss*new), broad_loss=counts(loss*broad))


def audit(folder, cfg, start):
    rows = (folder/"metrics.jsonl").read_bytes().splitlines()
    e = load_checkpoint(folder/f"state_{start}")
    if e.config != cfg or e.cycle != start:
        raise ValueError(f"Wrong starting state at {folder} {start}")
    e._inventory_choice_stride = 1_000_000
    past = deque(maxlen=5)
    results, trades = {}, 0
    for age in range(10):
        metrics, r = step(e, age)
        if metrics != json.loads(rows[e.cycle-1]):
            raise ValueError(f"Replay mismatch at {folder} {e.cycle}")
        t = as_trades(e)
        if len(t) != metrics["accepted_trade_count"]:
            raise ValueError("Incomplete transactions")
        trades += len(t)
        if r is not None:
            known, _, media = history(past, cfg.population, cfg.goods)
            results[e.cycle] = totals(r, t, known, media)
        past.append(observe(t, cfg.population, cfg.goods))
    if start == 490:
        check_state(e, folder)
    return dict(replayed_trades=trades, cycles=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    _worker_setup(8)
    cfgs = standardization_configs()
    manifest = json.loads((args.root/"experiment.json").read_bytes())
    build = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    if build != manifest["native_sha256"] or stock_configs(manifest["configs"]) != {k: asdict(c) for k,c in cfgs.items()}:
        raise ValueError("Mismatched research build or run")
    report = dict(native_sha256=build, arms={name: {} for name in cfgs})
    with AwakeGuard():
        for start in STARTS:
            for name, cfg in cfgs.items():
                sample = audit(args.root/name, cfg, start)
                report["arms"][name][start] = sample
                tmp = args.output.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, allow_nan=False))
                tmp.replace(args.output)
                print(start, name, sample["replayed_trades"], flush=True)
