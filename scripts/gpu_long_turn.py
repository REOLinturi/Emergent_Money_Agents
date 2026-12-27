"""Read-only replay of long GPU trading turns. Not a campaign runner or restart."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np


G = 100
CAP = G * G
EPS = float(np.float32(1.e-6))


def patterns(fills):
    """Consecutive fills, not consecutively attempted proposals. No lot attribution."""
    if not len(fills):
        return {"fills": 0}
    p, x, y = fills[:, [2, 3, 5]].astype(np.int64).T
    edges = list(zip(p.tolist(), x.tolist(), y.tolist()))
    repeats = Counter(edges)
    reverse = (x[1:] == y[:-1]) & (y[1:] == x[:-1])
    same = p[1:] == p[:-1]
    # The shortest exact period of a suffix of at least three repeats.
    period, run = 0, 0
    for lag in range(1, min(32, len(edges) // 3) + 1):
        j = len(edges) - 1
        while j >= lag and edges[j] == edges[j-lag]:
            j -= 1
        count = len(edges) - 1 - j + lag
        if count >= 3 * lag and count > run:
            period, run = lag, count
    return dict(fills=len(fills), peers=len(set(p)), goods=len(set(x) | set(y)),
                distinct_edges=len(repeats), largest_repeat=max(repeats.values()),
                spend_previous=int(np.sum(y[1:] == x[:-1])),
                reversal_same=int(np.sum(reverse & same)),
                reversal_other=int(np.sum(reverse & ~same)),
                consecutive_same_edge=int(np.sum(same & (x[1:] == x[:-1]) & (y[1:] == y[:-1]))),
                suffix_period=period, suffix_length=run,
                suffix_edges=[list(edge) for edge in edges[-period:]] if period else [])


def same_peer_bridges(fills, own, fields):
    """Z -> Y -> X. Test price overlap only, not stocks or a counterfactual choice."""
    first, second = fills[:-1], fills[1:]
    match = ((first[:, 3] == second[:, 5]) & (first[:, 5] != second[:, 3])
             & (first[:, 2] == second[:, 2]))
    if not match.any():
        return dict(count=0, price_overlap=0, leading=[])
    u, v = first[match], second[match]
    slot, z, y = u[:, [4, 5, 3]].astype(int).T
    x = v[:, 3].astype(int)
    # Both segments involve the same counterparty. Use the actual slot of each
    # quote rather than assuming a peer occurs just once in a contact table.
    s2 = v[:, 4].astype(int)
    lower = fields[s2, 2, x] / np.maximum(fields[slot, 1, z] * v[:, 11], EPS)
    upper = own[1, x] * u[:, 12] / np.maximum(own[2, z], EPS)
    overlap = lower < upper
    leaders = []
    for good, n in Counter(y.tolist()).most_common(5):
        ix = y == good
        # Both Y legs: peer gives Q / tx, owner later pays R / ty.
        # Report measured loss, not an amount assumed to come from the same lot.
        out = u[ix, 9] / np.maximum(u[ix, 11], EPS)
        back = v[ix, 9] * v[ix, 10]
        debit = back / np.maximum(v[ix, 12], EPS)
        loss = (out - u[ix, 9]) + (debit - back)
        leaders.append(dict(good=good, count=n, price_overlap=int(overlap[ix].sum()),
                            pairs=len(set(zip(z[ix].tolist(), x[ix].tolist()))),
                            peers=len(set(u[ix, 2])), received=float(u[ix, 9].sum()),
                            returned_gross=float(debit.sum()), fee=float(loss.sum()),
                            fee_fraction=float(loss.sum() / (out.sum() + debit.sum()))))
    return dict(count=len(y), price_overlap=int(overlap.sum()), leading=leaders)


def inspect_turn(rows, status, actor, stage, opening, closing, info):
    """Reconstruct only the owner's wallet; peers can concurrently trade elsewhere."""
    tried, settled, stale = map(int, status)
    size = CAP if tried == -1 else tried
    if stage not in (0, 1) or not 0 <= size <= CAP or rows.shape != (size, 13):
        raise ValueError("Invalid trace length or stage")
    if (opening.shape != (G,) or closing.shape != (G,) or
            info.shape != (9*G + G*(1+8*G),)):
        raise ValueError("Invalid packet shape")
    if not np.isfinite(rows).all() or not (np.isfinite(opening).all() and np.isfinite(closing).all()):
        raise ValueError("Non-finite turn")
    if np.any(opening < 0) or np.any(closing < 0):
        raise ValueError("Negative stock")
    if (np.any(rows[:, 0] != actor) or np.any(rows[:, 1] != 2-stage) or
            np.any(rows[:, :7] != np.floor(rows[:, :7]))):
        raise ValueError("Wrong trace identity")
    code = rows[:, 6].astype(int)
    if (np.any((code < 0) | (code > 7) | (code == 6)) or
            int((code == 0).sum()) != settled or int((code == 7).sum()) != stale):
        raise ValueError("Status and trace disagree")
    own = info[:9*G].reshape(9, G).astype(float)
    contacts = info[9*G:].reshape(G, 1+8*G)
    fields = contacts[:, 1:].reshape(G, 8, G).astype(float)
    x, slot, y = rows[:, 3:6].astype(int).T
    if (np.any((rows[:, 3:6] < 0) | (rows[:, 3:6] >= G)) or np.any(x == y) or
            np.any(rows[:, 2] < 0) or np.any(rows[:, 2] == actor) or
            np.any(rows[:, 2] != contacts[slot, 0])):
        raise ValueError("Invalid peer, slot or good")
    fills = rows[code == 0]
    x, slot, y = fills[:, 3:6].astype(int).T
    q, rate, tx, ty = fills[:, 9:13].T
    if (np.any(fills[:, 9:13] <= 0) or np.any(tx > 1) or np.any(ty > 1)
            or np.any(tx != fields[slot, 5, x]) or np.any(ty != fields[slot, 6, y])):
        raise ValueError("Invalid settlements or transparencies")
    rates = (fields[slot, 2, x] / np.maximum(fields[slot, 1, y]*tx, EPS)
             + own[1, x]*ty / np.maximum(own[2, y], EPS)) / 2.
    if not np.array_equal(rate, rates):
        raise ValueError("Settlement rate differs from packet")
    debit = (q * rate) / np.maximum(ty, EPS)
    sent = q / np.maximum(tx, EPS)
    bank = opening.astype(float, copy=True)
    for received, paid, credit, cost in zip(x, y, q, debit, strict=True):
        bank[paid] -= cost
        if bank[paid] < 0:
            raise ValueError("Overdrawn replay")
        if stage:
            bank[received] += credit
    if not np.array_equal(bank, closing):
        raise ValueError("Closing balance differs from replay")
    result = dict(actor=int(actor), stage=stage, hit_limit=tried == -1,
                  attempts=size, accepted=settled, stale=stale, refusals=size-settled-stale,
                  codes=np.bincount(code, minlength=8).tolist(), wallet_verified=True,
                  sequence=patterns(fills), tail=patterns(fills[-500:]))
    if stage:
        result['bridges'] = same_peer_bridges(fills, own, fields)
    if settled:
        gain = own[1, x]*q - own[2, y]*debit
        their_gain = fields[slot, 1, y]*(q*rate) - fields[slot, 2, x]*sent
        result.update(
            credit_quantiles=np.quantile(q, [0., .5, 1.]).tolist(),
            owner_negative=int((gain < 0).sum()), peer_negative=int((their_gain < 0).sum()),
            owner_gain=float(gain.sum()), peer_gain=float(their_gain.sum()),
            last_fills=fills[-4:, [2, 3, 5, 8, 9, 10, 11, 12]].tolist(),
            tail_median_first=float(np.median(q[-500:-250] if settled >= 500 else q)),
            tail_median_last=float(np.median(q[-250:])),
            x_role=Counter(map(int, own[3, x])), y_role=Counter(map(int, own[3, y])),
        )
    return result


def diagnose(t, cp, args):
    env = t.environment(cp)
    proof = t.read(t.VERIFY)
    t.guard_verified(env, proof)
    if not proof.get("money"):
        raise RuntimeError("Verify the money observer first")
    n, days = args.population, args.days
    plan = t.requirements(n, days, days, money=True)
    t.preflight(cp, plan)
    kernels = t.day.Kernels(cp, plan["pages"], True, True)
    e = t.resident.fresh(t.scaled_config(args.seed, "retail", n, G, G))
    dev = t.day.Day(cp, kernels, e, width=plan["width"], both=True,
                    fast_schedule=True, device_report=True)
    book = t.money_flow.MoneyBook(dev)
    args.output.mkdir()
    with (args.output / "turns.jsonl").open("x", encoding="utf-8") as log:
        def log_row(**fields):
            print(json.dumps(fields, allow_nan=False, separators=(",", ":")), file=log, flush=True)

        log_row(kind="diagnostic", schema=1, population=n, seed=args.seed, days=days,
                threshold=args.threshold, code=env["code"], kernel=kernels.sha256,
                observer=book.sha, start=t.now(), gpu=env["gpu"])
        capture = book.capture
        checked = 0

        def observe(grid, block, packet):
            nonlocal checked
            capture(grid, block, packet)
            lengths = dev.idle[:grid[0]].get()
            stage = int(packet[25])
            for j in np.flatnonzero((lengths >= args.threshold) | (lengths == -1)):
                j = int(j)
                actor = int(packet[4][j].get())
                status = dev.status[stage, actor].get()
                if status[0] != lengths[j]:
                    raise ValueError("Turn size differs from owner counter")
                length = CAP if lengths[j] == -1 else int(lengths[j])
                data = dict(rows=book.trace[j, :length].get(), status=status, actor=actor,
                            stage=stage, opening=dev.image[j, :G].get(),
                            closing=dev.local[j, :G].get(), info=dev.info[j].get())
                if length >= 4000:
                    with (args.output / f"day{cycle}-{actor}-{stage}.npz").open("xb") as file:
                        np.savez_compressed(file, **data)
                result = inspect_turn(**data)
                log_row(kind="turn", cycle=cycle, **result)
                checked += 1
                if result["hit_limit"]:
                    raise RuntimeError(f"Limit reached on day {cycle}; diagnostic turn saved")

        dev.fun.inventory = observe
        for cycle in range(1, days+1):
            before = checked
            book.begin(e)
            snap, stat = dev.step(e, full=False)
            if (e.cycle != cycle or stat["start"]+1 != cycle or
                    stat["layout"]["mean_friends"] != min(G, cycle-1)):
                raise ValueError("Wrong day or contact coverage")
            record = dev.readout.record(e, snap)
            book.end(e, record, stat)
            if cycle % 10 == 0 or cycle == days:
                book.close_window()
            totals = dev.counts[:, :, 0]
            line = dict(kind="day", cycle=cycle, peak=int(totals.max()), checked=checked,
                        over_threshold=int((totals >= args.threshold).sum()),
                        accepted=int(dev.counts[:, :, 1].sum()))
            if line["over_threshold"] != checked - before:
                raise ValueError("Missing or repeated inspected turn")
            log_row(**line)
            if cycle % 25 == 0 or cycle == days:
                t.say(line)
        log_row(kind="done", through=days, end=t.now(), checked=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--threshold", type=int, default=1200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.threshold <= CAP or (args.population > 512 and args.threshold < 500):
        parser.error("Use 1..10000 attempts, minimum 500 for larger populations")
    if args.output.exists():
        parser.error("Choose a new diagnostic directory")
    if os.name == "nt" and not ctypes.WinDLL("kernel32").SetPriorityClass(ctypes.c_void_p(-1), 64):
        raise OSError("Unable to set Idle process priority")
    from scripts.parallel_lab import tower as t
    t._worker_setup(8)
    t.priority()
    with t.worker_lock(t.ROOT / "tmp" / "tower.lock"), t.AwakeGuard():
        import cupy as cp
        diagnose(t, cp, args)


if __name__ == "__main__":
    main()
