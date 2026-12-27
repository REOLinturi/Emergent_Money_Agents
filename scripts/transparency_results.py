"""Summarize matched time windows. Pool transaction counts, not daily percentages."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.transparency_trial import ARMS, START, SEEDS, WINDOW


def summarize(rows):
    if not rows:
        raise ValueError("Empty window")
    m = {key: np.array([r["metrics"][key] for r in rows]) for key in rows[0]["metrics"]}
    groups = {}
    for key in rows[0]["groups"]:
        amount, loss, reverse, raw = np.sum([r["groups"][key] for r in rows], axis=0)
        groups[key] = dict(count=int(amount), per_cycle=amount/len(rows),
                           loss=loss/amount if amount else None,
                           reverse_loss=reverse/amount if amount else None,
                           raw_loss=raw/amount if amount else None)
    # Subtract sums, not rates: "other" elsewhere means non-broad, not common.
    by_rarity = {}
    rare = np.sum([r["groups"]["new_rare"] for r in rows], axis=0)
    common = np.sum([r["groups"]["new"] for r in rows], axis=0) - rare
    for label, (n, loss, _, raw) in (("g0_g7", rare), ("g8_g29", common)):
        by_rarity[label] = dict(count=int(n), loss=loss/n if n else None,
                                relief_on_observed_payments=(raw-loss)/n if n else None)
    def total(k):
        return sum(r[k] for r in rows)
    def share(num, den):
        return num/den if den else None
    thresholds = {}
    for prefix in ("", "new_"):
        broad = groups[prefix+"broad"]["loss"]
        other = groups[prefix+"other"]["loss"]
        thresholds[prefix+"payments"] = dict(
            max_loss_per_transfer=1-np.sqrt(1-other) if other is not None else None,
            two_transfers=1-(1-broad)**2 if broad is not None else None)
    return dict(cycles=[int(m["cycle"][0]), int(m["cycle"][-1])],
                observations=len(rows), friction_benchmark=thresholds,
                means={k: float(v.mean()) for k, v in m.items() if k != "cycle"},
                by_trade=groups, new_payments_by_rarity=by_rarity,
                work=total("consumption_work")/len(rows),
                rare_work_share=share(total("rare_work"), total("consumption_work")),
                rare_payment_share=share(groups["rare"]["count"], groups["pay"]["count"]),
                broad_payment_share=share(groups["broad"]["count"], groups["pay"]["count"]),
                rare_within_broad=share(groups["rare_broad"]["count"], groups["broad"]["count"]),
                rare_new_share=share(groups["new_rare"]["count"], groups["new"]["count"]),
                buyers=total("initiated")/len(rows),
                failures_per_cycle=float((m["proposed_trade_count"]-m["accepted_trade_count"]).mean()),
                min_ls=float(m["living_standard_mean"].min()), max_ls=float(m["living_standard_mean"].max()),
                maxima={k: max(r[k+"_max"] for r in rows) for k in ("sales_price", "purchase_price", "stock")})


def study(root, seeds, start, cycles):
    out = {}
    pooled = {arm: {} for arm in ARMS}
    builds = set()
    for seed in seeds:
        arms = {}
        for arm in ARMS:
            source = (root/f"{seed}_{arm}.json").read_bytes()
            run = json.loads(source)
            builds.add(run["native"])
            cfg = run["config"]
            if arm == "control":
                reference = cfg
            expected = reference.copy()
            if arm == "strength":
                expected["experimental_endogenous_standardization_strength"] = .75
            rows = run["records"]
            times = [r["metrics"]["cycle"] for r in rows]
            if (run["arm"] != arm or cfg != expected or cfg["seed"] != seed or
                    run["from_cycle"] != start or times != list(range(start+1, start+cycles+1))):
                raise ValueError(f"Inconsistent arm: {seed} {arm}")
            if not start:
                if arm == "control":
                    first = rows[0]["ledger"]
                elif arm == "receiver" and first != rows[0]["ledger"]:
                    raise ValueError("Treatment without previous observations")
            windows = dict(full=rows, first5=rows[:5], last10=rows[-10:])
            if len(rows) > 5:
                windows["after5"] = rows[5:]
            for key, window in windows.items():
                pooled[arm].setdefault(key, []).extend(window)
            arms[arm] = dict(source_sha256=hashlib.sha256(source).hexdigest(),
                             trades=sum(r["metrics"]["accepted_trade_count"] for r in rows),
                             windows={k:summarize(v) for k, v in windows.items()})
        out[seed] = dict(baseline=reference, arms=arms)
    if len(builds) != 1:
        raise ValueError("Inconsistent builds")
    return dict(build=builds.pop(), prior_cycles=WINDOW, from_cycle=start, cycles=cycles,
                treatment="strength: .50 -> .75; receiver: initial pair-cycle only, "
                          "discount .5*d/(d+4) where d=min(distinct sources,distinct outlets)>=2",
                pooled={arm: {k: summarize(v) for k, v in windows.items()}
                        for arm, windows in pooled.items()}, seeds=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--cycles", type=int, default=25)
    args = p.parse_args()
    result = study(args.root, (2063, 2081) if args.fresh else SEEDS,
                   0 if args.fresh else START, args.cycles)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False))
