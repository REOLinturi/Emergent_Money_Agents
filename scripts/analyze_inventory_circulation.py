"""Offline barter flow accounting. No decisions use this information."""
import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from emergent_money.state import ROLE_RETAILER

if __package__:
    from .trace_inventory_circulation import START, END
else:
    from trace_inventory_circulation import START, END


EPS = 1e-8
MAX_WINDOW = 12


def flag_turn(trades, *, windows=None):
    """Union of physically dominated contiguous windows within one inventory turn.

    No requirement that each trade spends exactly the preceding receipt.
    """
    flags = set()
    repeats = set()
    seen = set()
    for i, t in enumerate(trades):
        _, peer, inventory, triangle, x, y, *_ = t
        if not inventory:
            continue
        key = peer, x, y
        if key in seen:
            repeats.add(i)
        seen.add(key)
        if triangle:
            flags.add(i)
        balances = {}
        positive = 0
        for j in range(i, max(-1, i-MAX_WINDOW), -1):
            u = trades[j]
            if not u[2]:
                break
            for good, change in ((u[4], u[8]), (u[5], -u[11])):
                before = balances.get(good, 0.)
                after = before + change
                balances[good] = after
                positive += (after > EPS) - (before > EPS)
            if j < i and not positive and min(balances.values()) < -EPS:
                flags.update(range(j, i+1))
                if windows is not None:
                    windows.append((j, i))
    return flags, repeats


def paired_volume(trades, flags, totals):
    """Two-way delivered quantity removable by netting, not a proof of loss."""
    balances = defaultdict(float)
    clean = defaultdict(float)
    for i, t in enumerate(trades):
        if t[2]:
            for key, quantity in (((t[1], t[4]), t[8]), ((t[1], t[5]), -t[9])):
                balances[key] += quantity
                totals[key[1]]["two_way"] += abs(quantity)
                if i not in flags:
                    clean[key] += quantity
                    totals[key[1]]["two_way_clean"] += abs(quantity)
    for group, field in ((balances, "two_way"), (clean, "two_way_clean")):
        for (_, g), balance in group.items():
            totals[g][field] -= abs(balance)


def alternating(trades):
    """Same two counterparties repeatedly taking opposite sides of one pair."""
    marked = set()
    for i in range(3, len(trades)):
        a, b = trades[i-3], trades[i-2]
        if (a[2] and a[1] != b[1] and a[4] == b[5] and a[5] == b[4]
                and a[1] == trades[i-1][1] and b[1] == trades[i][1]
                and a[4:6] == trades[i-1][4:6] and b[4:6] == trades[i][4:6]):
            marked.update(range(i-3, i+1))
    return marked


class Bound:
    """Optimistically fund every clean dispatch without any third-party receipt."""
    def __init__(self, opening):
        self.allowance = opening.ravel().tolist()
        self.net = [0.] * len(self.allowance)
        self.unused = defaultdict(float)
        self.goods = opening.shape[1]

    def send(self, src, dst, good, net, stored, flagged):
        i, j = src*self.goods+good, dst*self.goods+good
        if not flagged:
            # Even an earlier same-peer receipt consumed elsewhere gets full
            # credit here. Never use a future receipt to justify a dispatch.
            key = i, dst
            cover = min(self.unused.get(key, 0.), net)
            if cover:
                self.unused[key] -= cover
            self.net[i] += max(0., net-cover)
        if stored:
            if flagged:
                self.allowance[j] += net
            else:
                self.unused[j, src] += net

    def minimum(self):
        residual = np.maximum(0., np.array(self.net) - self.allowance)
        return residual.reshape(-1, self.goods).sum(axis=0)


class Ledger:
    """Match quantities, not deals. A receipt becomes a new lot at every hop."""
    def __init__(self, opening, newest, observer=None):
        self.observer = observer
        self.leg_id = 0
        self.newest = newest
        self.goods = opening.shape[1]
        self.lots = [deque() for _ in range(opening.size)]
        self.amounts = opening.ravel().tolist()
        for q, amount in zip(self.lots, self.amounts):
            if amount:
                q.append([amount, None])
        self.stats = None

    def add(self, i, amount, tag=None):
        if amount > 0:
            self.lots[i].append([amount, tag])
            self.amounts[i] += amount

    def take(self, i, amount, delivery=None, *, phase=None):
        self.amounts[i] -= amount
        if self.amounts[i] < -1e-6:
            raise AssertionError(("Impossible debit", i, amount, self.amounts[i]))
        queue = self.lots[i]
        idx = -1 if self.newest else 0
        while amount > 0 and queue:
            lot = queue[idx]
            used = min(lot[0], amount)
            if self.observer is not None and lot[1] is not None:
                self.observer.withdraw(lot[1], used, delivery, phase)
            if delivery is not None:
                self.attribute(i % self.goods, lot[1], used, delivery)
            elif lot[1] is not None:
                # Attribute to receipt cohort, not to the withdrawal date.
                lot[1][-1]["used" if phase == 0 else "spoiled"] += used
            amount -= used
            lot[0] -= used
            if not lot[0]:
                queue.pop() if self.newest else queue.popleft()
        if amount > 1e-6:
            raise AssertionError(("Lot underflow", amount))

    def attribute(self, good, tag, used, delivery):
        dst, turn, cycle, countergood, stored, flagged, repeated, scale, upstream = delivery
        s = self.stats[good]
        q = used * scale
        if tag is not None:
            cohort = tag[-1]
            cohort["forward_tce"] += used - q
            if flagged or tag[5]:
                cohort["forward_suspect"] += q
            elif tag[0] == dst:
                cohort["back"] += q
            else:
                cohort["onward"] += q
                if cycle > tag[2]:
                    cohort["onward_later"] += q
        if flagged:
            s["loss_window"] += q
        elif tag is None:
            s["opening_or_production"] += q
        else:
            source, prior_turn, received, paid, merchant, suspect, prior_repeat, origins, _, _ = tag
            if suspect:
                s["from_loss_window"] += q
            elif source == dst:
                s["returned"] += q
            else:
                s["third"] += q
                if merchant:
                    s["third_merchant"] += q
                if not stored:
                    s["third_to_use"] += q
                if countergood != paid:
                    s["third_new_countergood"] += q
                if turn == prior_turn:
                    s["third_same_turn"] += q
                    if paid == countergood:
                        s["third_same_pair_turn"] += q
                elif cycle == received:
                    s["third_other_turn"] += q
                else:
                    s["third_later"] += q
                if not repeated and not prior_repeat:
                    s["third_no_repeat"] += q
                    if turn != prior_turn:
                        s["third_cross_turn_no_repeat"] += q
                    # In A -> B -> C -> D, a C lot stores the shares by A
                    # already relayed through B. Reject D == A as well.
                    if origins:
                        s["four_distinct"] += q * sum(v for a, v in origins.items() if a != dst)
                    if stored:
                        upstream[source] = upstream.get(source, 0.) + used
                    if turn != prior_turn and stored and countergood != paid:
                        s["strict"] += q

    def leg(self, src, dst, good, countergood, gross, net, stored, role, turn, cycle, flagged, repeated):
        upstream = {}
        self.leg_id += 1
        if self.observer is not None:
            self.observer.start(self.leg_id, src, good, net, role)
        self.take(src*self.goods+good, gross,
                  (dst, turn, cycle, countergood, stored, flagged, repeated, net/gross, upstream))
        if stored:
            self.stats[good]["stored_in"] += net
            for peer in upstream:
                upstream[peer] /= gross
            tag = (src, turn, cycle, countergood, role == ROLE_RETAILER, flagged, repeated, upstream,
                   self.leg_id, self.stats[good])
            self.add(dst*self.goods+good, net, tag)

    def reset_actor(self, actor, target, phase, allowance):
        # Phase 0 uses stock, 2 adds production, 4 adds leisure output then spoils.
        for g, value in enumerate(target):
            i = actor*self.goods+g
            diff = value - self.amounts[i]
            if (phase in (0, 5) and diff > 1e-6) or (phase in (2, 4) and diff < -1e-6):
                raise AssertionError(("Unexpected stock change", actor, phase, g, diff))
            if diff < 0:
                self.take(i, -diff, phase=phase)
            elif diff > 0:
                self.add(i, diff)
                if allowance is not None:
                    allowance[i] += diff
            self.amounts[i] = value

    def finish(self):
        for queue in self.lots:
            for amount, tag in queue:
                if tag is not None:
                    tag[-1]["held"] += amount


def account(data, cycle, ledgers, bound):
    opening = data["opening"]
    for book in ledgers.values():
        np.testing.assert_allclose(book.amounts, opening.ravel(), atol=1e-6, rtol=0.)
    totals = [defaultdict(float) for _ in range(opening.shape[1])]
    for book in ledgers.values():
        book.stats = [defaultdict(float) for _ in totals]
    trades = data["trades"].tolist()
    cursor = 0
    prep = data["after_prepare"].tolist()
    prod = data["after_production"].tolist()
    close = data["after_close"]
    spoiled = data["spoilage"].astype(float)
    before_spoil = (close + spoiled).tolist()
    close = close.tolist()
    for actor in range(len(opening)):
        turn = cycle*len(opening) + actor
        start = cursor
        while cursor < len(trades) and trades[cursor][0] == actor:
            cursor += 1
        seq = trades[start:cursor]
        flags, repeated = flag_turn(seq)
        alternation = alternating(seq)
        paired_volume(seq, flags, totals)
        i = 0
        for stage, post in enumerate((prep, prod)):
            for book in ledgers.values():
                book.reset_actor(actor, post[actor], 2*stage, bound.allowance if not book.newest else None)
            while i < len(seq) and seq[i][2] == stage:
                a, b, inventory, triangle, x, y, rx, ry, qx, qy, gx, gy = seq[i]
                bad, repeat = i in flags, i in repeated
                # The initiating party consumes x immediately in the needs stage.
                # The other party always places y into inventory.
                for src, dst, g, other, gross, net, stored, role in (
                    (b, a, x, y, gx, qx, inventory, rx), (a, b, y, x, gy, qy, True, ry)):
                    t = totals[g]
                    t["legs"] += 1
                    t["net"] += net
                    t["tce"] += gross - net
                    if not stored:
                        t["direct_use"] += net
                    if bad:
                        t["loss_legs"] += 1
                        t["loss_tce"] += gross - net
                    if triangle:
                        t["triangle_net"] += net
                    if repeat:
                        t["repeat_legs"] += 1
                        t["repeat_net"] += net
                    if repeat and not bad:
                        t["repeat_only"] += net
                    if i in alternation:
                        t["alternating"] += net
                        t["alternating_legs"] += 1
                    bound.send(src, dst, g, net, stored, bad)
                    for book in ledgers.values():
                        book.leg(src, dst, g, other, gross, net, stored, role, turn, cycle, bad,
                                 repeat or i in alternation)
                i += 1
        if i != len(seq):
            raise AssertionError("Wrong stage order")
        for book in ledgers.values():
            # Reported spoilage is f32. Respect the observed f64 balance
            # rather than manufacturing a tiny production or spoilage lot.
            target = before_spoil[actor].copy()
            for g, value in enumerate(target):
                i = actor*book.goods+g
                if abs(value-book.amounts[i]) <= max(1e-8, spoiled[actor, g]*1e-7):
                    target[g] = book.amounts[i]
            book.reset_actor(actor, target, 4, bound.allowance if not book.newest else None)
            book.reset_actor(actor, close[actor], 5, None)
    if cursor != len(trades):
        raise AssertionError("Wrong actor order")
    np.testing.assert_allclose([t["tce"] for t in totals], data["tce"], rtol=1e-10, atol=1e-8)
    for book in ledgers.values():
        np.testing.assert_allclose(book.amounts, data["closing"].ravel(), atol=1e-6, rtol=0.)
        for t, stats in zip(totals, book.stats):
            assigned = sum(stats[key] for key in ("opening_or_production", "loss_window",
                           "from_loss_window", "returned", "third"))
            if not math.isclose(assigned, t["net"], abs_tol=1e-5, rel_tol=1e-9):
                raise AssertionError(("Unassigned volume", assigned, t["net"]))
    return [dict(t, **{k: book.stats[i] for k, book in ledgers.items()}) for i, t in enumerate(totals)]


def summarize(series, goods):
    values = [rows[g] for rows in series for g in goods]
    def sums(rows):
        total = defaultdict(float)
        for row in rows:
            for key, value in row.items():
                if not isinstance(value, dict):
                    total[key] += value
        return dict(total)
    return dict(sums(values), **{k: sums(row[k] for row in values) for k in ("fifo", "lifo")})


def analyze(folder, cfg):
    series = []
    checksum = hashlib.sha256()
    for n in range(START, END+1):
        path = folder / f"{n}.npz"
        checksum.update(hashlib.sha256(path.read_bytes()).digest())
        with np.load(path) as data:
            if n == START:
                opening = data["opening"]
                if opening.shape != (cfg["population"], cfg["goods"]):
                    raise ValueError("Unexpected capture dimensions")
                ledgers = {"fifo": Ledger(opening, False), "lifo": Ledger(opening, True)}
                bound = Bound(opening)
            series.append(account(data, n, ledgers, bound))
        if n % 5 == 0:
            print(folder.name, n, flush=True)
    for book in ledgers.values():
        book.finish()
    for rows in series:
        for t in rows:
            for name in ledgers:
                row = t[name]
                out = sum(row[key] for key in ("used", "spoiled", "forward_tce", "forward_suspect",
                                               "back", "onward", "held"))
                if not math.isclose(out, row["stored_in"], rel_tol=1e-9, abs_tol=1e-5):
                    raise AssertionError(("Incomplete receipt accounting", name, out, row["stored_in"]))
    minimum = bound.minimum()
    by_good = []
    for g, value in enumerate(minimum):
        t = summarize(series, [g])
        if value > min(t[b]["third"] for b in ledgers) + 1e-4:
            raise AssertionError("Bound exceeds matched flows")
        by_good.append(dict(t, third_min=float(value)))
    result = dict(trace_sha256=checksum.hexdigest(), by_good=by_good)
    result["daily"] = {str(n): {key: summarize([rows], ids) for key, ids in
                       (("rare", range(8)), ("common", range(8, 30)))}
                       for n, rows in enumerate(series, START)}
    for label, goods in (("rare", range(8)), ("common", range(8, 30))):
        periods = {f"{i}-{j}": summarize(series[i-START:j-START+1], goods)
                   for i, j in ((20, 29), (30, 39), (40, 50), (START, END))}
        periods["20-50"]["third_min"] = float(minimum[list(goods)].sum())
        result[label] = periods
    return result


def report(root, output):
    experiment = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    result = dict(experiment=experiment, window=MAX_WINDOW, tolerance=EPS, arms={})
    for name, cfg in sorted(experiment["configs"].items()):
        if not (root / name / f"{END}.npz").exists():
            raise ValueError(f"Incomplete capture: {name}")
        result["arms"][name] = analyze(root / name, cfg)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report(args.root, args.output)
