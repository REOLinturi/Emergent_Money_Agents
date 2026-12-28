"""Audit same-peer Z -> Y -> X bridges after settlement. No simulation writes."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.gpu_long_turn import EPS, G, inspect_turn, prior_refusals


def quote(own, peer, x, z):
    """Match the float32 search order; settlement itself uses float64."""
    tx, ty = peer[5, x], peer[6, z]
    margin = peer[1, z] / max(peer[2, x], EPS) * tx
    margin -= own[2, z] / max(own[1, x]*ty, EPS)
    if not margin > 0:
        return 0.
    score = margin * own[3, z] * peer[3, x]
    return float(score / np.float32(2) if own[3, x] == 12 else score)


def offer(own, peer, held, bank, x, z, goal, cfg, *, unit_rate=None):
    """Non-mutating version of the inventory gate and the quantity after the price gate."""
    minimum, buffer = cfg[5:7]
    cap = peer[4 if peer[3, z] == 11 else 0, z]
    if (held[z] <= own[0, z]+np.float32(1) or bank[x] <= peer[0, x]+np.float32(1)
            or bank[z] >= cap-np.float32(1)):
        return 7, 0.
    tx, ty = float(peer[5, x]), float(peer[6, z])
    rate = (float(peer[2, x]) / max(float(peer[1, z])*tx, EPS)
            + float(own[1, x])*ty / max(float(own[2, z]), EPS)) / 2.
    if unit_rate is not None:
        # Offline, conditional price sensitivity only. Observed replay uses the midpoint.
        if not EPS < unit_rate < np.inf:
            raise ValueError("Invalid unit rate")
        rate = unit_rate
    q = (held[z]-own[0, z])*ty/max(rate, EPS)
    if q <= minimum:
        return 1, q
    q = min(q, goal, (bank[x]-peer[0, x])*tx)
    if q <= minimum:
        return 2, q
    q = min(q, (cap-bank[z])/max(rate, EPS))
    if q <= minimum:
        return (3 if peer[3, z] == 11 else 4), q
    q = float(np.float32(q-buffer))
    if q < minimum:
        return 5, q
    mine = held[z]-q*rate/max(ty, EPS)
    theirs = bank[x]-q/max(tx, EPS)
    if not (0 <= mine < held[z] and 0 <= theirs < bank[x] and
            held[x] < held[x]+q < np.inf and bank[z] < bank[z]+q*rate < np.inf):
        return 6, q
    return 0, q


def apply_peer(row, bank):
    x, y = int(row[3]), int(row[5])
    q, rate, tx = row[9:12]
    if min(q, rate, tx) <= 0 or tx > 1 or x == y:
        raise ValueError("Malformed external transfer")
    bank[x] -= q / max(tx, EPS)
    bank[y] += q * rate
    if bank[x] < 0:
        raise ValueError("Overdrawn partner")


def bridges(rows):
    accepted = np.flatnonzero(rows[:, 6] == 0)
    u, v = rows[accepted[:-1]], rows[accepted[1:]]
    keep = (u[:, 2] == v[:, 2]) & (u[:, 3] == v[:, 5]) & (u[:, 5] != v[:, 3])
    first, second = accepted[:-1][keep], accepted[1:][keep]
    return list(zip(first, second, prior_refusals(rows, first, second), strict=True))


def orders(own, external, n, m):
    if (own.shape != (n,) or external.shape != (m,) or
            any(not np.issubdtype(a.dtype, np.integer) or (a < 0).any() or
                (a[1:] <= a[:-1]).any() for a in (own, external)) or
            np.intersect1d(own, external).size):
        raise ValueError("Invalid group order")


def replay(*, actor, stage, info, rows, status, opening, closing, image,
           cfg, after, own_order, external_order, external, on_bridge=None):
    if stage != 1:
        raise ValueError("Inventory only")
    checked = inspect_turn(rows, status, actor, stage, opening, closing, info)
    orders(own_order, external_order, len(rows), len(external))
    if (info.dtype != np.float32 or image.shape != ((G+1)*G,) or image.dtype != np.float64
            or after.shape != (G, G) or cfg.shape != (7,) or external.shape != (len(external), 13)
            or any(not np.isfinite(a).all() for a in (info, image, after, cfg, external))
            or image.min() < 0 or after.min() < 0 or not np.array_equal(image[:G], opening)):
        raise ValueError("Invalid receipt context")
    own = info[:9*G].reshape(9, G)
    slots = info[9*G:].reshape(G, 1+8*G)
    fields = slots[:, 1:].reshape(G, 8, G)
    by_peer = {int(p): s for s, p in enumerate(slots[:, 0]) if p >= 0}
    if (len(by_peer) != np.sum(slots[:, 0] >= 0) or actor in by_peer or
            np.any(external[:, 6] != 0) or np.any(external[:, 0] == actor)
            or np.any(external[:, :7] != np.floor(external[:, :7]))
            or np.any((external[:, [3, 5]] < 0) | (external[:, [3, 5]] >= G))
            or not set(external[:, 2]) <= set(by_peer)):
        raise ValueError("Invalid cross-session identity")
    # These three wallets must stay separate. Only a locked check reveals
    # another session's updates, and then only for the two quoted goods.
    held = opening.copy()
    actual = image[G:].reshape(G, G).copy()
    believed = actual.copy()
    evidence = Counter(attempts=len(rows), accepted=checked["accepted"], external=len(external))
    matched = bridges(rows)
    before = {i: (j, cause) for i, j, cause in matched}
    later = {j: (i, cause) for i, j, cause in matched}
    ext = 0

    def advance(stop):
        nonlocal ext
        while ext < len(external) and (stop is None or external_order[ext] < stop):
            other = external[ext]
            apply_peer(other, actual[by_peer[other[2]]])
            ext += 1

    for idx, row in enumerate(rows):
        advance(own_order[idx])
        x, s, y, code = map(int, row[3:7])
        peer, bank = fields[s], actual[s]
        if quote(own, peer, x, y) != row[7]:
            raise ValueError(f"Different planned score at {idx}")
        outcome, quantity = offer(own, peer, held, bank, x, y, row[8], cfg)
        if (outcome != code or (code != 7 and quantity != row[9]) or
                (code == 7 and (bank[x] != row[9] or bank[y] != row[10]))):
            raise ValueError(f"Different locked settlement at {idx}: {outcome} vs {code}")
        if idx in before or idx in later:
            # Consecutive own fills. Buying Y with Z cannot change X, its
            # target, its history or its demand. Skipped attempts do not pay.
            if idx in before:
                other_idx, reason = before[idx]
                a, b, side = row, rows[other_idx], "before"
            else:
                other_idx, reason = later[idx]
                a, b, side = rows[other_idx], row, "after"
            final, initial = int(b[3]), int(a[5])
            best = quote(own, peer, final, initial)
            if side == "before":
                evidence["bridges"] += 1
                evidence["prior_other_capacity"] += int(reason in (3, 4))
                if on_bridge is not None:
                    on_bridge(idx, own.copy(), peer.copy(), held.copy(), believed[s].copy(), bank.copy())
            possible = []
            for name, view in (("visible", believed[s]), ("actual", bank)):
                ok, q = offer(own, peer, held, view, final, initial, b[8], cfg)
                can = bool(best > 0 and not ok)
                possible.append(can)
                evidence[side+"_"+name] += int(can)
                evidence[side+"_"+name+"_covers_x"] += int(can and q >= b[9])
            both = all(possible)
            evidence[side+"_both"] += int(both)
            evidence[side+"_both_preferred"] += int(both and best > row[7])
            evidence[side+"_both_preferred_blocked"] += int(
                both and best > row[7] and reason in (3, 4))
        if code == 0:
            apply_peer(row, bank)
            held[y] -= row[9]*row[10]/max(row[12], EPS)
            held[x] += row[9]
        believed[s, x], believed[s, y] = bank[x], bank[y]
    advance(None)
    if not np.array_equal(held, closing) or not np.array_equal(actual, after):
        raise ValueError("Incomplete cross-session replay")
    if evidence["bridges"] != checked["bridges"]["count"]:
        raise ValueError("Inconsistent bridge count")
    return dict(hit_limit=checked["hit_limit"], counts=dict(evidence))


def run(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    for key in ("actor", "stage"):
        data[key] = int(data[key].item())
    return replay(**data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path, help="Local schema-3 inventory turn NPZ")
    args = parser.parse_args()
    if args.out.exists() or len({p.resolve() for p in args.files}) != len(args.files):
        parser.error("Use a new report and unique input names")
    results = [run(p) for p in args.files]
    totals = Counter()
    for r in results:
        totals.update(r["counts"])
    report = dict(scope="observed inventory turns; no chained counterfactual",
                  included=len(results), turns=results, totals=dict(totals))
    data = json.dumps(report, allow_nan=False, indent=2)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(data + "\n")
    print(json.dumps(report["totals"]))


if __name__ == "__main__":
    main()
