"""Paired mature replay: record actual decisions, local alternatives and payment access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path, array_fields
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .run_inventory_pairs import research_config, SEEDS
    from .trace_inventory_choices import FIELDS, STRIDE, TRADE_KEYS, audit
    from .trace_inventory_circulation import TRADE
    from .payment_access import step
else:
    from run_inventory_pairs import research_config, SEEDS
    from trace_inventory_choices import FIELDS, STRIDE, TRADE_KEYS, audit
    from trace_inventory_circulation import TRADE
    from payment_access import step


FIRST, LAST = 380, 450
BEGIN, END = FIRST-5, LAST+3


def as_trades(engine):
    raw = engine._inventory_trades.reshape(-1, len(TRADE_KEYS))
    trades = np.zeros(len(raw), dtype=TRADE)
    for k, v in zip(TRADE_KEYS, raw.T, strict=True):
        trades[k] = v
    return trades


def check_state(engine, path):
    ref = load_checkpoint(path)
    if ref.config != engine.config or ref.cycle != engine.cycle:
        raise AssertionError("Wrong saved state")
    fields = dict(array_fields(ref.state))
    for k, v in array_fields(engine.state):
        np.testing.assert_array_equal(v, fields[k], err_msg=k)


def capture(seed, pairs, states, root):
    name = f"{seed}_inventory_bid"
    log = (pairs/name/"metrics.jsonl").read_bytes()
    lines = log.splitlines()
    dest = root/name
    engine = load_checkpoint(dest/"state_374")
    if engine.cycle != BEGIN-1 or engine.config != research_config(seed):
        raise ValueError("Wrong baseline")
    engine._inventory_choice_stride = STRIDE
    engine._payment_access = np.zeros((6, *engine.state.stock.shape))
    counts = {}
    for n in range(BEGIN, END+1):
        # Observe whole-payment-good substitution even in the five history cycles.
        metrics, r = step(engine, n-BEGIN+6)
        if metrics != json.loads(lines[n-1]):
            raise AssertionError((name, n, "metrics mismatch"))
        if n in (385, 410):
            check_state(engine, states/name/f"state_{n}")
        t = as_trades(engine)
        if len(t) != metrics["accepted_trade_count"]:
            raise AssertionError("Transaction count mismatch")
        use = ~t["inventory"]
        for k, col in zip(("actor", "peer", "x", "y", "q", "gross"),
                          ("actor", "peer", "x", "y", "x_net", "y_gross"), strict=True):
            np.testing.assert_array_equal(r[k], t[col][use])
        rows = engine._inventory_choices.reshape(-1, len(FIELDS))
        counts[n] = dict(trades=len(t), payments=int(use.sum()), **audit(rows, t, n, STRIDE))
        if FIRST <= n <= LAST:
            np.save(dest/f"options_{n}.npy", rows)
        np.savez(dest/f"trade_{n}.npz", trades=t, good_none=r["good_best"] == 0,
                 lot_none=r["lot_best"] == 0, stock=engine.state.stock,
                 tce=engine.state.market.periodic_tce_cost)
        if n % 15 == 0 or n == END:
            print(name, n, counts[n], flush=True)
    return dict(baseline_sha256=hashlib.sha256(log).hexdigest(), counts=counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pairs", "states", "root"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    digest = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    dest = args.root/"capture.json"
    result = json.loads(dest.read_text()) if dest.exists() else dict(native_sha256=digest, arms={})
    if result["native_sha256"] != digest:
        raise ValueError("Different capture build")
    _worker_setup(8)
    with AwakeGuard():
        for seed in SEEDS:
            if str(seed) not in result["arms"]:
                result["arms"][str(seed)] = capture(seed, **vars(args))
                dest.write_text(json.dumps(result, indent=1))
