"""Find minimal physically losing subsequences; audit overlapping coverage separately."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .analyze_inventory_circulation import START, END, flag_turn
else:
    from analyze_inventory_circulation import START, END, flag_turn


def classify(seq, stats):
    windows = []
    flags, _ = flag_turn(seq, windows=windows)
    if not flags:
        return
    minimal = {}
    triangles = set()
    closed = set()
    two_goods = set()
    one_peer = set()
    last_start = -1
    # Endpoints arrive in increasing order and shortest window first for each end.
    for start, end in windows:
        if start <= last_start:
            continue
        last_start = start
        n = end-start+1
        peers = len({t[1] for t in seq[start:end+1]})
        paid = {t[5] for t in seq[start:end+1]}
        received = {t[4] for t in seq[start:end+1]}
        if paid == received:
            closed.update(range(start, end+1))
            stats["closed_windows"] += 1
        if peers == 1:
            one_peer.update(range(start, end+1))
        if len(paid | received) == 2:
            two_goods.update(range(start, end+1))
        stats[f"windows_{n}"] += 1
        stats[f"peers_{peers}"] += 1
        if n == 2:
            stats[f"pair_peers_{peers}"] += 1
        if n == 3:
            a, b, c = seq[start:end+1]
            if a[4] == b[5] and b[4] == c[5] and c[4] == a[5]:
                stats["pass_first"] += 1
            elif a[5] == b[4] and b[5] == c[4] and c[5] == a[4]:
                stats["replace_first"] += 1
                triangles.update(range(start, end+1))
            else:
                stats["other_three"] += 1
                stats[f"other_three_{len(paid | received)}_goods"] += 1
        for i in range(start, end+1):
            minimal[i] = min(n, minimal.get(i, n))
    for i in flags:
        t = seq[i]
        for good, net in ((t[4], t[8]), (t[5], t[9])):
            if good < 8:
                stats["union"] += net
                if i in closed:
                    stats["closed_minimal"] += net
                if i in one_peer:
                    stats["one_peer_minimal"] += net
                if i in two_goods:
                    stats["two_goods_minimal"] += net
                if i in triangles and not t[3]:
                    stats["replace_only"] += net
                stats[f"minimal_{minimal.get(i, 'outside')}"] += net
                if good == 0:
                    stats["g0_union"] += net
                    if i in minimal:
                        stats["g0_minimal"] += net


def analyze(root, reference):
    if json.loads((root / "experiment.json").read_text()) != reference["experiment"]:
        raise ValueError("Mismatched artifacts")
    report = {}
    for name, arm in reference["arms"].items():
        expected = arm["rare"]["20-50"]["fifo"]["loss_window"]
        if not expected:
            continue
        stats = Counter()
        for n in range(START, END+1):
            with np.load(root / name / f"{n}.npz") as data:
                trades = data["trades"]
                rows = trades.tolist()
                cut = np.flatnonzero(np.diff(trades["actor"]))+1
                start = 0
                for end in [*cut, len(rows)]:
                    classify(rows[start:end], stats)
                    start = end
        np.testing.assert_allclose(stats["union"], expected, rtol=1e-10)
        report[name] = dict(stats)
        print(name, stats, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        result = analyze(args.root, json.loads(args.reference.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
