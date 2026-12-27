"""Reconstruct clean A->B->C flows and follow C through the next three closes."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from emergent_money.state import ROLE_RETAILER

if __package__:
    from .analyze_inventory_circulation import START, END, Ledger, Bound, account
else:
    from analyze_inventory_circulation import START, END, Ledger, Bound, account


HORIZON = 3
COLUMNS = np.dtype([
    ("in_id", "i4"), ("out_id", "i4"), ("a", "i4"), ("b", "i4"), ("c", "i4"),
    ("g", "i2"), ("paid", "i2"), ("obtained", "i2"), ("cycle", "i2"), ("age", "i2"),
    ("same_turn", "?"), ("merchant", "?"), ("c_merchant", "?"), ("direct", "?"),
    ("lot", "f8"), ("q", "f8"), ("use", "f8"), ("spoil", "f8"), ("tce", "f8"),
    ("back", "f8"), ("flagged", "f8"), ("onward", "f8"), ("changed", "f8"),
    ("to_stock", "f8"), ("bridge", "f8")
])
IX = {key: i for i, key in enumerate(COLUMNS.names)}
FATES = ("use", "spoil", "tce", "back", "flagged", "onward")


class Follow:
    """FIFO/LIFO across receipts, proportional mixture within a single receipt."""

    def __init__(self):
        self.pending = defaultdict(list)
        self.rows = defaultdict(list)

    def start(self, leg_id, src, good, net, role):
        self.leg_id, self.b, self.g, self.net = leg_id, src, good, net
        self.c_merchant = role == ROLE_RETAILER

    def withdraw(self, tag, used, delivery, phase):
        a, prev, received, paid, merchant, suspect, repeat, _, in_id, _ = tag
        if delivery is not None:
            c, turn, cycle, obtained, stored, bad, duplicate, scale, _ = delivery
        for row in self.pending.get(in_id, ()):
            # Fate columns are fractions of the net lot at C, not of its gross cost.
            fraction = used / row[IX["lot"]]
            if delivery is None:
                row[IX["use" if phase == 0 else "spoil"]] += fraction
                continue
            q = fraction * scale
            row[IX["tce"]] += fraction - q
            if c == a or c == row[IX["a"]]:
                row[IX["back"]] += q
            elif bad or duplicate:
                row[IX["flagged"]] += q
            else:
                row[IX["onward"]] += q
                if stored:
                    row[IX["to_stock"]] += q
                if obtained != paid:
                    row[IX["changed"]] += q
                    if prev != turn and row[IX["paid"]] not in (paid, obtained) and not row[IX["same_turn"]]:
                        row[IX["bridge"]] += q
        if (delivery is None or cycle > END-HORIZON or a == c or suspect or repeat
                or bad or duplicate or self.net <= 0):
            return
        row = [in_id, self.leg_id, a, self.b, c, self.g, paid, obtained, cycle, cycle-received,
               prev == turn, merchant, self.c_merchant, not stored, self.net, used*scale,
               float(not stored), 0., 0., 0., 0., 0., 0., 0., 0.]
        self.rows[cycle].append(row)
        if stored:
            self.pending[self.leg_id].append(row)

    def close(self, cycle):
        rows = self.rows.pop(cycle-HORIZON, [])
        for row in rows:
            self.pending.pop(row[IX["out_id"]], None)
        data = np.array([tuple(row) for row in rows], dtype=COLUMNS)
        if np.any(sum(data[key] for key in FATES) > 1+1e-8):
            raise AssertionError("Overdrawn delivery")
        return data


def reconstruct(root, output, arm, reference):
    folder = output / arm
    checksum = hashlib.sha256()
    for n in range(START, END+1):
        path = root / arm / f"{n}.npz"
        checksum.update(hashlib.sha256(path.read_bytes()).digest())
        with np.load(path) as data:
            if n == START:
                opening = data["opening"]
                if opening.shape != (3000, 30):
                    raise ValueError("Expected 3000/30 captures")
                ledgers = {key: Ledger(opening, key == "lifo", Follow()) for key in ("fifo", "lifo")}
                bound = Bound(opening)
                for key in ledgers:
                    (folder / key).mkdir(parents=True, exist_ok=True)
            account(data, n, ledgers, bound)
        if n >= START+HORIZON:
            birth = n-HORIZON
            for key, book in ledgers.items():
                rows = book.observer.close(n)
                for group, mask in (("rare", rows["g"] < 8), ("common", rows["g"] >= 8)):
                    target = reference["daily"][str(birth)][group][key].get("third_no_repeat", 0.)
                    np.testing.assert_allclose(rows["q"][mask].sum(), target, rtol=1e-9, atol=1e-5)
                np.save(folder / key / f"{birth}.npy", rows)
        if n % 5 == 0:
            print(arm, n, flush=True)
    if checksum.hexdigest() != reference["trace_sha256"]:
        raise ValueError("Trace checksum mismatch")
    return checksum.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("experiment_results/inventory_circulation_20_50.json"))
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        ref = json.loads(args.reference.read_text(encoding="utf-8"))
        digest = {}
        for seed in (2039, 2053):
            arm = f"{seed}_inventory_bid"
            digest[arm] = reconstruct(args.root, args.output, arm, ref["arms"][arm])
        (args.output / "traces.json").write_text(json.dumps(digest, indent=2), encoding="utf-8")
