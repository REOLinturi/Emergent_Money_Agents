"""Remove each covered purchase and its memory increment independently, offline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .mature_capture import FIRST, LAST, BEGIN, END, SEEDS, FIELDS, STRIDE, TRADE_KEYS, research_config
    from .payment_access import step
else:
    from mature_capture import FIRST, LAST, BEGIN, END, SEEDS, FIELDS, STRIDE, TRADE_KEYS, research_config
    from payment_access import step


def chosen(rows, t):
    r = dict(zip(FIELDS, rows.T, strict=True))
    idx = r["index"].astype(int)
    good = r["g"].astype(int)
    mask = (t["x"][idx] == good) & (r["stock"] >= r["need"])
    i = idx[mask]
    q = r["q"][mask]
    if np.any(q <= 0) or np.any(np.diff(i) <= 0):
        raise AssertionError("Inconsistent choices")
    np.testing.assert_array_equal(q, t["x_net"][i])
    return i, q - r["no_pay_q"][mask]


def assign(rows, t):
    """Use independent slots for repeated decisions; only reuse across actors/goods."""
    idx, change = chosen(rows, t)
    slots = {}
    assigned, increments = {}, {}
    for i, diff in zip(idx.tolist(), change.tolist(), strict=True):
        a, x = int(t["actor"][i]), int(t["x"][i])
        h = slots.get((a, x), 0)
        assigned[i] = h
        if 0 < diff < t["x_net"][i]:
            increments[i] = (h+1, diff)
        slots[a, x] = h+1+int(i in increments)
    return assigned, increments, max(slots.values(), default=0)


def follow(seed, pairs, root):
    name = f"{seed}_inventory_bid"
    log = (pairs/name/"metrics.jsonl").read_text().splitlines()
    dest = root/name
    engine = load_checkpoint(dest/"state_374")
    if engine.cycle != BEGIN-1 or engine.config != research_config(seed):
        raise ValueError("Wrong baseline")
    # Keep the transaction log for equality checks, not a second candidate census.
    engine._inventory_choice_stride = 1_000_000
    active = {}
    info = {}
    for n in range(BEGIN, END+1):
        with np.load(dest/f"trade_{n}.npz") as record:
            t, closing, tce = record["trades"], record["stock"], record["tce"]
        if FIRST <= n <= LAST:
            assigned, inc, size = assign(np.load(dest/f"options_{n}.npy"), t)
        else:
            assigned, inc, size = {}, {}, 0
        active = {k: v for k, v in active.items() if n-v[0] <= 3}
        depth = max(size, 6, 1+max((k[0] for k in active), default=-1))
        z = np.zeros((depth, *engine.state.stock.shape))
        for key in active:
            z[key] = engine._payment_access[key]
        for i, h in assigned.items():
            a, x = int(t["actor"][i]), int(t["x"][i])
            if a % STRIDE != (n-1) % STRIDE or (h, a, x) in active:
                raise AssertionError("Overlapping samples")
            active[h, a, x] = (n, i, False, float(t["x_net"][i]))
            if i in inc:
                j, diff = inc[i]
                if (j, a, x) in active:
                    raise AssertionError("Overlapping increments")
                active[j, a, x] = (n, i, True, diff)
        engine._payment_picks = assigned
        engine._payment_increments = inc
        engine._payment_access = z
        metrics, r = step(engine, n-BEGIN)
        if metrics != json.loads(log[n-1]):
            raise AssertionError((name, n, "metrics mismatch"))
        np.testing.assert_array_equal(engine.state.stock, closing)
        np.testing.assert_array_equal(engine.state.market.periodic_tce_cost, tce)
        np.testing.assert_array_equal(engine._inventory_trades.reshape(-1, len(TRADE_KEYS)),
                                      np.column_stack([t[k] for k in TRADE_KEYS]))
        if r is None:
            continue
        tags = np.array(engine._payment_tags, dtype=int).reshape(-1, 2)
        ix = tags[:, 0]
        if len(ix) != len(r["q"]) or t["inventory"][ix].any():
            raise AssertionError("Incorrect payment link")
        for k, col in zip(("actor", "peer", "x", "y", "q", "gross"),
                          ("actor", "peer", "x", "y", "x_net", "y_gross"), strict=True):
            np.testing.assert_array_equal(r[k], t[col][ix])
        origins = np.array([active[h, int(t["actor"][i]), int(t["y"][i])] for i, h in tags],
                           dtype=float).reshape(-1, 4)
        if np.any(origins[:, 0] >= n) or np.any(origins[:, 3] < r["removed"]):
            raise AssertionError("Future or excessive withdrawal")
        np.savez(dest/f"uses_{n}.npz", origins=origins, ids=ix, **r)
        info[n] = dict(covered=len(assigned), increments=len(inc), depth=depth, observed=len(ix))
        if n % 15 == 0 or n == END:
            print(name, n, info[n], flush=True)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pairs", "root"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    digest = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    dest = args.root/"lots.json"
    result = json.loads(dest.read_text()) if dest.exists() else dict(native_sha256=digest, arms={})
    if result["native_sha256"] != digest:
        raise ValueError("Different tracking build")
    _worker_setup(8)
    with AwakeGuard():
        for seed in SEEDS:
            if str(seed) not in result["arms"]:
                result["arms"][str(seed)] = follow(seed, **vars(args))
                dest.write_text(json.dumps(result, indent=1))
