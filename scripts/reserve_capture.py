"""Passive quote replay for last usable payments, never trades on a shadow quote."""
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.equal_capture import TRACE, OUT, PAIRS, SEEDS
from scripts.mature_capture import BEGIN, FIRST, LAST, research_config, as_trades, check_state

DEST = Path("runs/last_reserve_2039_2053")


def gate(floor):
    return (np.asarray(floor, dtype=np.float32) + np.float32(1)).astype(float)


def last(t, meta):
    return meta[:, 1] - t["y_gross"] <= gate(meta[:, 3])


def capture(seed):
    name = f"{seed}_inventory_bid"
    dest = DEST/name
    dest.mkdir(exist_ok=True, parents=True)
    metrics = PAIRS/name/"metrics.jsonl"
    log = metrics.read_bytes().splitlines()
    engine = load_checkpoint(TRACE/name/"state_374")
    assert engine.cycle == BEGIN-1 and engine.config == research_config(seed)
    engine._inventory_choice_stride = 1_000_000
    engine._quote_audit = True
    stats = dict(binary=digest(Path(native_binary_path())), source=digest(metrics), days={})
    for n in range(BEGIN, LAST+1):
        if n == FIRST:
            engine._reserve_audit = True
        assert _metrics_payload(engine.step(), engine) == json.loads(log[n-1]), (name, n)
        t = as_trades(engine)
        with np.load(TRACE/name/f"trade_{n}.npz") as f:
            np.testing.assert_array_equal(t, f["trades"])
            np.testing.assert_array_equal(engine.state.stock, f["stock"])
            np.testing.assert_array_equal(engine.state.market.periodic_tce_cost, f["tce"])
        if n in (385, 410):
            check_state(engine, Path("runs/payment_access_2039_2053")/name/f"state_{n}")
        if n < FIRST:
            continue
        meta = engine._quote_trades.reshape(-1, 5)
        with np.load(OUT/name/f"q_{n}.npz") as f:
            np.testing.assert_array_equal(meta, f["meta"])
            np.testing.assert_array_equal(engine._quote_rows.reshape(-1, 11), f["rows"])
        rows = engine._reserve_rows.reshape(-1, 12)
        marks = rows[:, 1] < 0
        np.testing.assert_array_equal(rows[marks, 0], np.flatnonzero(last(t, meta)))
        assert np.all(rows[marks, 3] == 1), (name, n, rows[marks & (rows[:, 3] != 1), 0][:10])
        path = dest/f"quotes_{n}.npy"
        np.save(path, rows[~marks])
        stats["days"][n] = dict(trades=len(t), last=int(marks.sum()), quotes=int((~marks).sum()),
                                sha256=digest(path))
        if n % 10 == 0:
            print(name, n, stats["days"][n], flush=True)
    (dest/"verified.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    _worker_setup(8)
    with AwakeGuard():
        for seed in SEEDS:
            capture(seed)
