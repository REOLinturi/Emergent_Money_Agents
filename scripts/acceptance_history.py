"""Join local histories to frozen payment-position outcomes; no simulation calls."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .analyze_positions import (AGENTS, GOODS, SIZE, SEEDS, WINDOW, BEGIN,
                                    FIRST, LAST, transfers, last_before, counts)
else:
    from analyze_positions import (AGENTS, GOODS, SIZE, SEEDS, WINDOW, BEGIN,
                                   FIRST, LAST, transfers, last_before, counts)


def observe(t, day, pairs, swaps):
    """Observe both legs. Reversing the direction reverses the countergood too."""
    left, right = transfers(t)
    keys = np.column_stack((left, right)).ravel()
    pos = keys//AGENTS
    other = np.column_stack((t["x"], t["y"])).ravel()
    pair = (np.minimum(t["actor"], t["peer"])*AGENTS
            + np.maximum(t["actor"], t["peer"]))
    ids = np.flatnonzero(~t["inventory"])
    earlier_pair = last_before(pair, day, pairs, ids)
    earlier_good = last_before(pos*GOODS+other, day, swaps, 2*ids)
    marks = np.zeros(SIZE, np.uint32)
    np.bitwise_or.at(marks, pos, np.left_shift(np.uint32(1), other.astype(np.uint32)))
    return dict(marks=marks, deals=counts(pos), recipients=np.unique(keys),
                used=left[ids]//AGENTS, pair=earlier_pair, swap=earlier_good)


def summarize(past):
    """Five active-cycle counts, and non-overlapping five-cycle blocks over twenty."""
    days = list(past)
    marks = np.stack([d["marks"] for d in days[-WINDOW:]])
    active = marks != 0
    breadth = counts(np.unique(np.concatenate([d["recipients"] for d in days[-WINDOW:]]))//AGENTS)
    out = dict(days=active.sum(axis=0), kinds=np.bitwise_count(np.bitwise_or.reduce(marks, axis=0)),
               lag=np.where(active.any(axis=0), 1+np.argmax(active[::-1], axis=0), WINDOW+1),
               count=sum(d["deals"] for d in days[-WINDOW:]), breadth=breadth)
    if len(days) == 4*WINDOW:
        blocks = np.bitwise_or.reduce(np.stack([d["marks"] for d in days]).reshape(4, WINDOW, SIZE), axis=1)
        out.update(blocks=(blocks != 0).sum(axis=0),
                   kinds20=np.bitwise_count(np.bitwise_or.reduce(blocks, axis=0)),
                   count20=sum(d["deals"] for d in days),
                   breadth20=counts(np.unique(np.concatenate([d["recipients"] for d in days]))//AGENTS))
    else:
        for k in ("blocks", "kinds20", "count20", "breadth20"):
            out[k] = np.full(SIZE, -1)
    return out


def outcomes(days, start):
    names = ("stranger", "stranger_none", "none", "novel", "novel_none",
             "both_new", "both_new_none", "time_none", "time_new")
    flags = {k: np.zeros(SIZE, bool if not k.startswith("time_") else float) for k in names}
    for lag in range(3):
        d = days[start+lag]
        used = d["used"]
        new = d["pair"] < start-WINDOW
        different = d["swap"] < start-WINDOW
        unique = d["blocked"][lag]
        if len(used) != len(unique):
            raise AssertionError("Mismatched payment order")
        for label, cond in (("stranger", new), ("stranger_none", new & unique),
                            ("none", unique), ("novel", different), ("novel_none", different & unique),
                            ("both_new", different & new), ("both_new_none", different & new & unique)):
            flags[label][used[cond]] = True
        # A lower bound on own manufacturing time represented by any single pivotal
        # purchase, not the sum of several mutually dependent counterfactuals.
        for label, cond in (("time_none", unique), ("time_new", new & unique)):
            np.maximum.at(flags[label], used[cond], d["hours"][cond])
    return flags


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(trace, positions, panel):
    past = deque(maxlen=4*WINDOW)
    pairs = np.zeros(AGENTS**2, np.int16)
    swaps = np.zeros(SIZE*GOODS, np.int16)
    days, cols = {}, {}
    stamp = hashlib.sha256()
    for n in range(BEGIN, LAST+3):
        if FIRST <= n <= LAST:
            idx = np.flatnonzero(panel["cycle"] == n)
            ids = panel["key"][idx]
            features = summarize(past)
            for k, v in features.items():
                if k in panel:
                    np.testing.assert_array_equal(panel[k][idx], v[ids], err_msg=f"{n} {k}")
                else:
                    cols.setdefault(k, []).append(v[ids].astype(np.int32 if k.endswith("20") else np.int8))
        path = trace/f"trade_{n}.npz"
        stamp.update(bytes.fromhex(digest(path)))
        with np.load(path) as f:
            entry = observe(f["trades"], n, pairs, swaps)
        past.append(entry)
        if n < FIRST:
            continue
        days[n] = entry
        path = positions/f"position_{n}.npz"
        stamp.update(bytes.fromhex(digest(path)))
        with np.load(path) as f:
            entry.update(blocked=f["none"][:3], hours=f["hours"])
        if n >= FIRST+2:
            idx = np.flatnonzero(panel["cycle"] == n-2)
            ids = panel["key"][idx]
            for k, v in outcomes(days, n-2).items():
                if k in panel:
                    np.testing.assert_array_equal(panel[k][idx], v[ids], err_msg=f"{n-2} {k}")
                else:
                    cols.setdefault(k, []).append(v[ids])
            del days[n-2]
    return {k: np.concatenate(v) for k, v in cols.items()}, stamp.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trace", "positions", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _worker_setup(8)
    info = {}
    with AwakeGuard():
        for seed in SEEDS:
            name = f"{seed}_inventory_bid"
            source = args.positions/name/"holdings.npz"
            with np.load(source) as f:
                panel = {k: f[k] for k in ("cycle", "key", "count", "breadth", "stranger", "stranger_none", "none")}
            data, checksum = build(args.trace/name, args.positions/name, panel)
            dest = args.out/f"{seed}.npz"
            np.savez(dest, **data)
            info[seed] = dict(panel_sha256=digest(source), history_sha256=digest(dest),
                              inputs_sha256=checksum, positions=len(panel["key"]))
            print(seed, info[seed], flush=True)
        (args.out/"checks.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
