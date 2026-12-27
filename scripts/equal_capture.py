"""Audit feasible residual consumption offers without altering any decision."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from scripts.mature_capture import BEGIN, END, SEEDS, research_config, as_trades, check_state

TRACE = Path("runs/payment_mature_2039_2053")
OUT = Path("runs/equal_cost_2039_2053")
PAIRS = Path("runs/inventory_pairs_3000_30_100_2039_2053")


def capture(seed, before):
    name = f"{seed}_inventory_bid"
    trace, dest = TRACE/name, OUT/name
    dest.mkdir(exist_ok=True, parents=True)
    lines = (PAIRS/name/"metrics.jsonl").read_bytes().splitlines()
    engine = load_checkpoint(trace/"state_374")
    assert engine.cycle == BEGIN-1 and engine.config == research_config(seed)
    engine._quote_audit = True
    if before:
        engine._quote_before = True
    engine._inventory_choice_stride = 1_000_000
    counts = {}
    np.save(dest/"talent.npy", engine.state.talent_mask)
    np.save(dest/"base.npy", engine.state.base_need)
    for n in range(BEGIN, END+1):
        efficiency = engine.state.efficiency.copy()
        elastic = engine.state.market.elastic_need.copy()
        seller = np.stack([engine.state.reputation_product_experience,
                           engine.state.reputation_seller_activity,
                           engine.state.reputation_seller_breadth], axis=-1)
        metrics = _metrics_payload(engine.step(), engine)
        assert metrics == json.loads(lines[n-1]), (name, n)
        s = engine.state
        with np.load(trace/f"trade_{n}.npz") as f:
            trades = as_trades(engine)
            np.testing.assert_array_equal(trades, f["trades"])
            np.testing.assert_array_equal(s.stock, f["stock"])
            np.testing.assert_array_equal(s.market.periodic_tce_cost, f["tce"])
        if n in (385, 410):
            check_state(engine, Path("runs/payment_access_2039_2053")/name/f"state_{n}")
        rows = engine._quote_rows.reshape(-1, 11)
        meta = engine._quote_trades.reshape(len(trades), 5)
        if before:
            floor = s.base_need + (s.needs_level[:, None]-1).clip(min=0)*elastic
            np.testing.assert_array_equal(floor[trades["actor"], trades["y"]], meta[:, 3])
            # A receiver updates transparency at its own turn end. For the
            # active seller this always uses the previous cycle's reputation.
            np.savez(dest/f"pre_{n}.npz", rows=rows, floor=floor,
                     seller=seller[trades["actor"], trades["y"]])
        else:
            np.savez(dest/f"q_{n}.npz", rows=rows, meta=meta, efficiency=efficiency,
                     opened=engine._quote_opened.reshape(s.stock.shape),
                     closed=engine._quote_closed.reshape(s.stock.shape),
                     spoilage=s.spoilage, limit=s.stock_limit)
        counts[n] = [len(trades), len(rows)]
        if n == BEGIN or n % 10 == 0 or n == END:
            print(name, n, counts[n], flush=True)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", action="store_true")
    before = parser.parse_args().before
    _worker_setup(8)
    digest = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    with AwakeGuard():
        for seed in SEEDS:
            dest = OUT/f"{'before' if before else 'capture'}_{seed}.json"
            if dest.exists():
                assert json.loads(dest.read_text())["sha256"] == digest
                continue
            result = dict(sha256=digest, trades_and_quotes=capture(seed, before))
            dest.write_text(json.dumps(result, indent=1))
