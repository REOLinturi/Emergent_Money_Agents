"""Isolated inventory decisions. Never opens or modifies a simulation run."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np

from scripts.gpu_long_turn import CAP, EPS, G, inspect_turn


X, Y, Z = 85, 0, 58  # final good, bridge, initial payment
GOODS = [X, Y, Z]
CASES = ("pair", "full", "thin", "rank")
LIMITS = (100, 200, 400, 760, 1500, 3000, 10000)
WALLETS = {"sparse": (71., 98.), "stocked": (22749., 3.55)}


def packet(case, capacity, wallet):
    """Fixed opening wallets. Only the peer's ceiling, not its endowment, varies."""
    if case not in CASES or capacity not in LIMITS or wallet not in WALLETS:
        raise ValueError("Unregistered counterfactual")
    info = np.zeros(9*G + G*(1+8*G), dtype=np.float32)
    own = info[:9*G].reshape(9, G)
    slots = info[9*G:].reshape(G, 1+8*G)
    slots[:, 0] = -1
    peer, other = slots[:2, 1:].reshape(2, 8, G)
    slots[0, 0] = 1
    opening = np.zeros((G+1, G), dtype=np.float64)
    # Prices, ranks and scales rounded from a diagnostic example, not a replay.
    for party in (own, peer, other):
        party[1:3] = 1
        party[3] = 10
    peer[5:7] = other[5:7] = 1
    own[:5, GOODS] = [[280342, 71, 176693], [1, .0863, .04374],
                      [1, .09084, .04374], [10, 11, 12], [539855, 22749, 61809488]]
    peer[:7, GOODS] = [[17318, 3.55, 9778], [1, .15897, .14481],
                       [1, .18313, .15243], [10, 11, 11], [123085, capacity, 5444724],
                       [.9212, .99186, .99188], [.91506, .99267, .99276]]
    owner_y, peer_y = WALLETS[wallet]
    opening[0, GOODS] = [0, owner_y, 7000000]
    opening[1, GOODS] = [650000, peer_y, 9778]
    if case in ("full", "thin"):
        # A third party's better headline price. It can accept 1 or 2 units
        # of Z: exactly on the closed side of the gate, or open but too small.
        slots[1, 0] = 2
        other[:5, Z] = [10, .45, .46, 11, 12]
        opening[2, X] = 5000
        opening[2, Z] = 11 if case == "full" else 10
    elif case == "rank":
        # No third party. Both indirect quotations rank above the direct one.
        peer[1, Y] = .17
        peer[1, Z] = .105
        peer[2, Y] = .175
        own[1, Y] = .09
    return info, opening


def verify_peers(rows, opening, closing):
    """No other blocks intervene; reconstruct every peer debit and credit."""
    wallet = opening[1:].copy()
    for row in rows[rows[:, 6] == 0]:
        x, s, y = map(int, row[3:6])
        q, rate, tx = row[9:12]
        wallet[s, x] -= q / max(tx, EPS)
        wallet[s, y] += q * rate
        if wallet[s, x] < 0:
            raise ValueError("Counterparty overdrawn")
    if not np.array_equal(wallet, closing[1:]):
        raise ValueError("Counterparty balance differs from replay")


def evaluate(cp, inv, kernel, cfg, info, opening):
    arrays = np.array([0], np.int32), cfg, info, opening
    inv.schema(*arrays, G, G)
    inputs = [cp.asarray(a) for a in arrays]
    stock = cp.empty_like(inputs[3])
    observed = cp.empty((G, G), cp.float32)
    counts, paid = (cp.empty(1, cp.int32) for _ in range(2))
    trace = cp.empty((CAP, 13), cp.float64)
    compact = cp.empty((CAP, 4), cp.float64)
    kernel((1,), (128,), (*map(np.int32, (G, G, CAP, 1)), *inputs, stock,
                          observed, counts, trace, paid, compact))
    count, settled = int(counts.get()[0]), int(paid.get()[0])
    if not -1 <= count <= CAP:
        raise ValueError(f"Kernel failed: {count}")
    return ((count, settled, 0), trace[:CAP if count == -1 else count].get(),
            stock.get(), observed.get())


def summarize(status, rows, closing, info, opening):
    check = inspect_turn(rows, status, 0, 1, opening[0], closing[0], info)
    verify_peers(rows, opening, closing)
    mask = rows[:, 6] == 0
    direct = mask & (rows[:, 3] == X) & (rows[:, 5] == Z)
    if check["owner_negative"] or check["peer_negative"]:
        raise ValueError("Negative bilateral gain")
    return dict(attempts=check["attempts"], accepted=check["accepted"],
                hit_limit=check["hit_limit"], codes=check["codes"],
                repeated_bridge=check["bridges"]["count"],
                after_other_capacity=check["bridges"]["prior_other_capacity"],
                direct_count=int(direct.sum()), direct_x=float(rows[direct, 9].sum()),
                acquired_x=float(closing[0, X]-opening[0, X]),
                spent_z=float(opening[0, Z]-closing[0, Z]),
                lost_y=float(opening[:, Y].sum()-closing[:, Y].sum()),
                peers_verified=True, owner_verified=True,
                first_attempts=rows[:4, [2, 3, 5, 6, 7, 9]].tolist(),
                tail=check["tail"], trace_sha256=hashlib.sha256(rows.tobytes()).hexdigest())


def compare(a, b):
    if a[0] != b[0] or len(a) != 4 or len(b) != 4 or not all(
            np.array_equal(x, y) for x, y in zip(a[1:], b[1:], strict=True)):
        raise ValueError("Rescore and incremental kernels disagree")


def experiment(t, cp):
    from scripts.parallel_lab import inventory as inv

    env = t.environment(cp)
    t.guard_verified(env, t.read(t.VERIFY))
    cfg = inv.constants(t.scaled_config(2163, "retail", 20000, G, G))
    source = inv.KERNEL.read_text(encoding="utf-8")
    modules = [inv.precise(cp, inv.VARIANTS[k]+source) for k in ("base", "delta")]
    kernels = [module.get_function("inventory") for module in modules]
    results = []
    for wallet, case in itertools.product(WALLETS, CASES):
        for capacity in LIMITS:
            info, opening = packet(case, capacity, wallet)
            a, b = [evaluate(cp, inv, k, cfg, info, opening) for k in kernels]
            compare(a, b)
            result = summarize(*a[:3], info, opening)
            results.append(dict(wallet=wallet, case=case, capacity_y=capacity, **result))
            if wallet == "stocked":
                print(case, capacity, result["attempts"], result["hit_limit"],
                      result["direct_count"], round(result["acquired_x"], 2), flush=True)
    return dict(schema=1, scope="synthetic isolated inventory only; not a population run",
                cap=CAP, gpu=env["gpu"], goods=GOODS, initial_y=WALLETS, parameters=cfg.tolist(),
                base_equals_delta=True, kernel_sha256=inv.digest(inv.KERNEL),
                probe_sha256=inv.digest(Path(__file__)), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    if output.exists() or output.suffix != ".json" or not output.parent.is_dir():
        parser.error("Choose a new JSON in an existing directory")
    if os.name == "nt" and not ctypes.WinDLL("kernel32").SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise OSError("Unable to set Idle process priority")
    from scripts.parallel_lab import tower as t
    t._worker_setup(8)
    t.priority()
    with t.worker_lock(t.ROOT / "tmp" / "tower.lock"), t.AwakeGuard():
        import cupy as cp
        result = experiment(t, cp)
    data = json.dumps(result, allow_nan=False, indent=2)
    with output.open("x", encoding="utf-8") as f:
        f.write(data + "\n")


if __name__ == "__main__":
    main()
