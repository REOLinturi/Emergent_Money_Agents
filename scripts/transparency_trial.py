"""Isolated paired transparency experiments; the production DLL is not installed or replaced."""
import argparse
from collections import deque
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import _metrics_payload, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.equal_capture import TRACE, PAIRS
from scripts.mature_capture import SEEDS, as_trades, research_config

WINDOW = 5
START = 410
STATES = Path("runs/payment_access_2039_2053")
ARMS = ("control", "strength", "receiver")


def observe(t, n, g):
    """Update both parties' own histories, including non-initiated swaps."""
    a, b, x, y = [t[k].astype(np.int64) for k in ("actor", "peer", "x", "y")]
    sent = np.r_[a*g+y, b*g+x]
    got = np.r_[a*g+x, b*g+y]
    contacts = np.r_[b, a]
    marks = np.zeros(n*g, np.uint32)
    np.bitwise_or.at(marks, sent, np.uint32(1) << np.r_[x, y].astype(np.uint32))
    return dict(pairs=np.unique(a*n+b), out=np.bincount(sent, minlength=n*g),
                incoming=np.bincount(got, minlength=n*g), kinds=marks,
                outlets=np.unique(sent*n+contacts), sources=np.unique(got*n+contacts))


def history(days, n, g):
    """No visibility outside one's own trades. No product ID weights."""
    known = np.zeros((n, n), bool)
    if not days:
        return known, np.zeros((n, g), np.float32), np.zeros((n, g), bool)
    for d in days:
        a, b = divmod(d["pairs"], n)
        known[a, b] = known[b, a] = True
    def breadth(key):
        ids = np.unique(np.concatenate([d[key] for d in days]))
        return np.bincount(ids//n, minlength=n*g)
    buyers, sellers = breadth("outlets"), breadth("sources")
    # Cap each partner at one vote per direction. Require two independent
    # counterparties in each direction and saturate halfway at four.
    depth = np.minimum(buyers, sellers)
    relief = np.where(depth >= 2, .5*depth/(depth+4.), 0.)
    marks = np.stack([d["kinds"] for d in days])
    media = ((marks != 0).sum(axis=0) == WINDOW) & (buyers >= 2)
    media &= (sum(d["out"] for d in days) >= 10)
    media &= np.bitwise_count(np.bitwise_or.reduce(marks, axis=0)) >= 6
    return known, relief.reshape(n, g).astype(np.float32), media.reshape(n, g)


def terms(raw, discount):
    return raw + (np.float32(1)-raw)*discount


def measure(t, log, known, relief, media, apply, efficiency):
    a, b, x, y = [t[k] for k in ("actor", "peer", "x", "y")]
    new = ~known[a, b]
    first = np.zeros(len(t), bool)
    pair = np.minimum(a, b)*len(known)+np.maximum(a, b)
    first[np.unique(pair, return_index=True)[1]] = True
    raw_x, raw_y = log[:, :2].astype(np.float32).T
    tx, ty = t["x_net"]/t["x_gross"], t["y_net"]/t["y_gross"]
    rx, ry = relief[a, x]*new, relief[b, y]*new
    np.testing.assert_allclose(tx, terms(raw_x, rx if apply else 0), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(ty, terms(raw_y, ry if apply else 0), atol=1e-12, rtol=1e-12)
    pay = ~t["inventory"]
    broad = media[a, y]
    loss = 1-ty
    missing = log[:, 2] < 0
    rare = y < 8
    hours = t["x_net"]/efficiency[a, x]
    result = dict(new_dyads=int((first & new).sum()), initiated=int(np.unique(a[pay]).size),
                  consumption_work=float(hours[pay].sum()), rare_work=float(hours[pay & rare].sum()),
                  active_payments=int((pay & broad).sum()), missing=int((missing & pay).sum()))
    groups = dict(pay=pay, broad=pay & broad, other=pay & ~broad, rare=pay & rare,
                  rare_broad=pay & rare & broad, new=pay & new & first,
                  new_broad=pay & new & first & broad, new_other=pay & new & first & ~broad,
                  new_rare=pay & new & first & rare, familiar=pay & new & first & (ry > 0),
                  missing_familiar=pay & new & first & missing & (ry > 0),
                  both_broad=pay & new & first & broad & media[b, y],
                  old=pay & ~new, all_new=first & new, new_missing=pay & new & first & missing)
    result["groups"] = {k: [int(m.sum()), float(loss[m].sum()), float((1-tx[m]).sum()),
                            float((1-raw_y[m]).sum(dtype=float))] for k, m in groups.items()}
    return result


def setup(seed, arm, fresh):
    cfg = research_config(seed)
    past = deque(maxlen=WINDOW)
    if fresh:
        e = SimulationEngine.create(config=cfg)
    else:
        name = f"{seed}_inventory_bid"
        e = load_checkpoint(STATES/name/f"state_{START}")
        assert e.config == cfg and e.cycle == START
        for n in range(START-WINDOW+1, START+1):
            with np.load(TRACE/name/f"trade_{n}.npz") as f:
                past.append(observe(f["trades"], cfg.population, cfg.goods))
    if arm == "strength":
        e.config = replace(cfg, experimental_endogenous_standardization_strength=.75)
    e._inventory_choice_stride = 1_000_000
    e._transparency_log = True
    return e, past


def run(seed, arm, cycles, fresh=False):
    e, past = setup(seed, arm, fresh)
    cfg = e.config
    n, g = cfg.population, cfg.goods
    records = []
    original = not fresh and arm == "control"
    name = f"{seed}_inventory_bid"
    if original:
        ref = (PAIRS/name/"metrics.jsonl").read_text().splitlines()
    for _ in range(cycles):
        known, relief, media = history(past, n, g)
        if arm == "receiver":
            e._receiver_known, e._receiver_relief = known, relief
        if original:
            # Exercise the same native branch at exactly zero treatment.
            e._receiver_known, e._receiver_relief = known, np.zeros_like(relief)
        efficiency = e.state.efficiency.copy()
        metrics = _metrics_payload(e.step(), e)
        detail = e._native_basket_execution
        assert detail["selected"] == "optimized" and detail["rayon_workers"] == 8
        t = as_trades(e)
        assert len(t) == metrics["accepted_trade_count"]
        if original:
            assert metrics == json.loads(ref[e.cycle-1])
            with np.load(TRACE/name/f"trade_{e.cycle}.npz") as f:
                np.testing.assert_array_equal(t, f["trades"])
                np.testing.assert_array_equal(e.state.stock, f["stock"])
                np.testing.assert_array_equal(e.state.market.periodic_tce_cost, f["tce"])
        obs = measure(t, e._transparency_log.reshape(len(t), 3), known, relief, media,
                      arm == "receiver", efficiency)
        for k in ("sales_price", "purchase_price", "stock"):
            v = getattr(e.state, k)
            assert np.isfinite(v).all() and v.min() >= 0
            obs[k+"_max"] = float(v.max())
        obs["ledger"] = hashlib.sha256(t.tobytes()).hexdigest()
        records.append(dict(metrics=metrics, **obs))
        past.append(observe(t, n, g))
        if len(records) == 1 or len(records) % 5 == 0:
            print(seed, arm, e.cycle, round(metrics["living_standard_mean"], 3),
                  obs["groups"]["new"][:2], flush=True)
    return dict(config=asdict(cfg), arm=arm, from_cycle=e.cycle-cycles, records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cycles", type=int, default=25)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    if args.cycles <= 0 or (not args.fresh and args.cycles > 43):
        p.error("Check the recorded replay horizon")
    _worker_setup(8)
    if getattr(_load_native_search_module(), "RECEIVER_STUDY_ABI", None) != 1:
        raise RuntimeError("Missing isolated transparency build")
    digest = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    args.root.mkdir(parents=True, exist_ok=True)
    with AwakeGuard():
        for seed in args.seeds or SEEDS:
            for arm in args.arms:
                path = args.root/f"{seed}_{arm}.json"
                if path.exists():
                    raise FileExistsError(path)
                result = run(seed, arm, args.cycles, args.fresh)
                path.write_text(json.dumps(dict(native=digest, **result), allow_nan=False))
