"""Remove each opening inventory position in a private, history-fixed shadow ledger."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .mature_capture import BEGIN, END, FIRST, SEEDS, TRADE_KEYS, research_config
    from .payment_access import step
else:
    from mature_capture import BEGIN, END, FIRST, SEEDS, TRADE_KEYS, research_config
    from payment_access import step


HORIZON = 7


def opening(state):
    need = state.base_need + np.maximum(state.needs_level[:, None]-1, 0)*state.market.elastic_need
    free = np.where(state.stock > need+np.float32(1), state.stock-need, 0.)
    return dict(free=free, need=need, role=state.role.copy(), ask=state.sales_price.copy(),
                bid=state.purchase_price.copy())


def unpack(n, engine, r, trades, none, positions):
    """Align the sparse payment tags with the original trace and opening dates."""
    paid = np.flatnonzero(~trades["inventory"])
    ids = np.full(len(trades), -1)
    ids[paid] = np.arange(len(paid))
    tag = np.asarray(engine._payment_tags, dtype=int).reshape(-1, 2)
    ix, slot = tag.T
    i, lag = ids[ix], (n-slot) % HORIZON
    if (len(r["q"]) != len(ix) or np.any(i < 0) or np.any(n-lag < FIRST)
            or len(np.unique(i*HORIZON + lag)) != len(ix)):
        raise AssertionError("Wrong transaction tags")
    for k, col in zip(("actor", "peer", "x", "y", "q", "gross"),
                      ("actor", "peer", "x", "y", "x_net", "y_gross"), strict=True):
        np.testing.assert_array_equal(r[k], trades[col][ix])
    np.testing.assert_array_equal(r["good_best"] == 0, none[i])
    if (np.any(r["removed"] <= 0)
            or np.any(r["removed"] > positions[slot, trades["actor"][ix], trades["y"][ix]])):
        raise AssertionError("Overdrawn initial balance")
    shape = (HORIZON, len(paid))
    out = {}
    conditions = dict(none=r["lot_best"] == 0, partial=r["lot_best"] < r["q"],
                      short=(r["lot_best"] == 0) & (r["time"] > r["spare"]),
                      cut=r["retained"] < r["q"], upper_short=r["lot_sum"] < r["q"],
                      dearer=(r["retained"] < r["q"]) & (r["lot_best"] >= r["q"]) &
                             (r["lot_cost"] > r["cost"]*(1+1e-8)))
    for name, flag in conditions.items():
        out[name] = np.zeros(shape, bool)
        out[name][lag, i] = flag
    out["removed"] = np.zeros(shape)
    out["removed"][lag, i] = r["removed"]
    out["hours"] = np.zeros(len(paid))
    out["hours"][i] = r["time"]
    return out


def capture(seed, trace, pairs, out):
    name = f"{seed}_inventory_bid"
    log = (pairs/name/"metrics.jsonl").read_bytes()
    lines = log.splitlines()
    path = trace/name
    dest = out/name
    dest.mkdir(parents=True, exist_ok=True)
    engine = load_checkpoint(path/"state_374")
    if engine.cycle != BEGIN-1 or engine.config != research_config(seed):
        raise ValueError("Unexpected baseline")
    engine._inventory_choice_stride = 1_000_000
    # In selected mode no later receipt is credited, not even a repurchase.
    engine._payment_picks = {}
    positions = np.zeros((HORIZON, *engine.state.stock.shape))
    count = payments = cases = 0
    for n in range(BEGIN, END+1):
        if n == FIRST:
            # step(age=0) used the original six slots during warm-up.
            engine._payment_access = positions.copy()
        if n >= FIRST:
            initial = opening(engine.state)
            positions[n % HORIZON] = initial["free"]
            engine._payment_access[n % HORIZON] = initial["free"]
        metrics, r = step(engine, n-BEGIN)
        if metrics != json.loads(lines[n-1]):
            raise AssertionError((name, n, "metrics mismatch"))
        with np.load(path/f"trade_{n}.npz") as f:
            t, none = f["trades"], f["good_none"]
            np.testing.assert_array_equal(engine.state.stock, f["stock"])
            np.testing.assert_array_equal(engine.state.market.periodic_tce_cost, f["tce"])
            np.testing.assert_array_equal(engine._inventory_trades.reshape(-1, len(TRADE_KEYS)),
                                          np.column_stack([t[k] for k in TRADE_KEYS]))
        count += len(t)
        if n < FIRST:
            continue
        data = unpack(n, engine, r, t, none, positions)
        payments += len(none)
        cases += int(data["none"].sum())
        np.savez(dest/f"position_{n}.npz", **initial, **data)
        if n % 10 == 0 or n in (FIRST, END):
            print(seed, n, count, payments, cases, flush=True)
    return dict(trades=count, payments=payments, overlaps=cases,
                baseline_sha256=hashlib.sha256(log).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trace", "pairs", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    digest = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    dest = args.out/"replay.json"
    result = json.loads(dest.read_text()) if dest.exists() else dict(native_sha256=digest, arms={})
    if result["native_sha256"] != digest:
        raise ValueError("Different capture build")
    _worker_setup(8)
    with AwakeGuard():
        for seed in SEEDS:
            if str(seed) not in result["arms"]:
                result["arms"][str(seed)] = capture(seed, **vars(args))
                dest.write_text(json.dumps(result, indent=1))
