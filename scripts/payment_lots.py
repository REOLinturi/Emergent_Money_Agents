"""Link the previous payment-memory sample to the availability of later consumption."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .payment_access import step
    from .run_inventory_pairs import research_config, SEEDS
    from .trace_inventory_choices import FIELDS
else:
    from payment_access import step
    from run_inventory_pairs import research_config, SEEDS
    from trace_inventory_choices import FIELDS


def picks(rows, trades):
    r = dict(zip(FIELDS, rows[rows[:, FIELDS.index("q")] > 0].T, strict=True))
    idx, g = r["index"].astype(int), r["g"].astype(int)
    chosen = trades["x"][idx] == g
    actor = trades["actor"][idx]
    survivor = np.bincount(idx, (~chosen) & (r["no_pay_q"] > 0))[idx] > 0
    paid = trades[~trades["inventory"]]
    already_paid = np.isin(actor*30 + g, paid["actor"]*30 + paid["y"])
    mask = chosen & (r["stock"] >= r["need"]) & (r["no_pay_q"] <= 0) & survivor & ~already_paid
    return idx[mask]


def follow(seed, pairs, trace, choices, expected):
    name = f"{seed}_inventory_bid"
    engine = load_checkpoint(choices/name)
    if engine.cycle != 19 or engine.config != research_config(seed):
        raise ValueError("Expected the cycle 19 inventory-bid state")
    log = (pairs/name/"metrics.jsonl").read_text().splitlines()
    active, cases = {}, []
    for n in range(20, 48):
        with np.load(trace/name/f"{n}.npz") as record:
            t = record["trades"]
            closing = record["closing"]
        active = {k: v for k, v in active.items() if n-v["cycle"] <= 3}
        if n > 20:
            keep = np.zeros_like(engine._payment_access)
            for key in active:
                keep[key] = engine._payment_access[key]
            engine._payment_access = keep
        assigned = {}
        if 25 <= n <= 44:
            selected = picks(np.load(choices/name/f"{n}.npy"), t)
            for i in selected:
                a, g = int(t["actor"][i]), int(t["x"][i])
                h = next(j for j in range(6) if (j, a, g) not in active)
                case = dict(cycle=n, index=int(i), actor=a, g=g, peer=int(t["peer"][i]),
                            original=int(t["y"][i]), size=float(t["x_net"][i]), later=[])
                cases.append(case)
                assigned[int(i)] = h
                active[h, a, g] = case
        engine._payment_picks = assigned
        metrics, r = step(engine, n-20)
        if metrics != json.loads(log[n-1]):
            raise AssertionError((name, n, "metrics mismatch"))
        np.testing.assert_array_equal(engine.state.stock, closing)
        if r is None:
            continue
        indices = {}
        for j, (i, h) in enumerate(np.array(engine._payment_tags, dtype=int).reshape(-1, 2)):
            if (t["inventory"][i] or t["actor"][i] != r["actor"][j] or t["peer"][i] != r["peer"][j]
                    or t["x_net"][i] != r["q"][j] or t["y_gross"][i] != r["gross"][j]
                    or t["x"][i] != r["x"][j] or t["y"][i] != r["y"][j]):
                raise AssertionError("Trade alignment failed")
            case = active[h, int(r["actor"][j]), int(r["y"][j])]
            if r["removed"][j] > case["size"]:
                raise AssertionError("More removed than the selected lot")
            indices[i, h] = j
        for (h, a, g), case in active.items():
            if n == case["cycle"]:
                continue
            used = ((t["actor"] == a) & ~t["inventory"] & (t["y"] == g)
                    & (t["x"] != case["original"]) & (t["peer"] != case["peer"]))
            for i in np.flatnonzero(used):
                j = indices.get((i, h))
                payment = dict(cycle=n, index=int(i), x=int(t["x"][i]), peer=int(t["peer"][i]),
                               gross=float(t["y_gross"][i]), q=float(t["x_net"][i]), removed=0.)
                if j is not None:
                    payment.update({k: float(r[k][j]) for k in (
                        "held", "floor", "removed", "retained", "lot_best", "lot_sum",
                        "lot_disjoint", "lot_cost", "cost", "spare", "time")})
                case["later"].append(payment)

    counts = {}
    for group in ("rare", "common"):
        s = Counter()
        for case in cases:
            if (case["g"] < 8) != (group == "rare"):
                continue
            uses = case["later"]
            exposed = [p for p in uses if p["removed"] > 0]
            cut = [p for p in exposed if p["retained"] < p["q"]]
            s.update(n=1, spent=int(bool(uses)), residual=int(bool(exposed)), impaired=int(bool(cut)),
                     whole_intact=int(any(p["removed"] == case["size"] for p in cut)),
                     no_full=int(any(p["lot_best"] < p["q"] for p in cut)),
                     no_offer=int(any(p["lot_best"] == 0 for p in cut)),
                     no_offer_intact=int(any(p["lot_best"] == 0 and p["removed"] == case["size"]
                                             for p in cut)))
        ref = expected["arms"][name][group]
        if (s["n"], s["spent"]) != (ref["payments_prior_n"], ref["payments_prior_spends"]):
            raise AssertionError("Not the previous sample")
        counts[group] = s
    print(seed, counts, flush=True)
    return dict(counts=counts, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "trace", "choices", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    prior = Path("experiment_results/inventory_payment_choices.json").read_bytes()
    result = dict(native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
                  prior_sha256=hashlib.sha256(prior).hexdigest(), arms={})
    _worker_setup(8)
    with AwakeGuard():
        for seed in SEEDS:
            result["arms"][seed] = follow(seed, args.pairs, args.trace, args.choices, json.loads(prior))
            args.out.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
