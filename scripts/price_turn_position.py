"""Descriptive audit of position in the serial turn order. Never used by the agents."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_household_panel import read_panel
from scripts.run_price_trials import configuration
from scripts.run_stock_comparison import stock_config


def quintiles(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 5 or x.size % 5 or not np.isfinite(x).all():
        raise ValueError("Need five complete, equal groups in turn order")
    return x.reshape(5, -1).mean(axis=1)


def position(panel, talents, start, end):
    """Compare equal groups; adjust only for pre-existing innate differences."""
    n = len(talents)
    if n < 5 or n % 5 or start < 1 or end < start or end > len(panel["mean"]):
        raise ValueError("Invalid turn position window")
    policy = np.repeat(np.eye(5), n // 5, axis=0)
    ability = np.asarray(talents, dtype=float)
    if ability.ndim != 2 or not np.isin(ability, (0., 1.)).all():
        raise ValueError("Expected the original product-by-product talent flags")
    # Centering: group intercepts refer to the same population talent mix.
    # Do not control for choices, prices, contacts or realized learning.
    design = np.column_stack((policy, ability - ability.mean(axis=0)))
    s = slice(start - 1, end)
    target = panel["target"][s]
    x = panel["mean"][s]
    gap = panel["shortfall"][s]
    fixed = panel["fixed"][s]
    if (x.shape != (end - start + 1, n) or any(t.shape != x.shape for t in (target, gap, fixed))
            or not np.isfinite(x).all() or not (x > 0).all() or not (target > 0).all()
            or not ((gap >= 0) & (gap <= 1)).all() or not (fixed >= 0).all()):
        raise ValueError("Invalid outcomes for a group")
    np.testing.assert_allclose(1 - x / target, gap, atol=1e-6, rtol=0.)
    values = dict(living=x, fixed=fixed, target=target, missed=gap > .01, severe=gap > .20,
                  basic=fixed < .99, log_living=np.log(x))
    y = np.column_stack([a.mean(axis=0) for a in values.values()])
    coeff, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Talent and turn groups cannot be separated")
    result = {}
    for i, (name, a) in enumerate(values.items()):
        group = quintiles(y[:, i])
        adjusted = coeff[:5, i]
        np.testing.assert_allclose(adjusted.mean(), group.mean(), atol=1.e-10)
        d = a[:, -(n // 5):].mean(axis=1) - a[:, :n // 5].mean(axis=1)
        result[name] = dict(raw=group.tolist(), at_common_talents=adjusted.tolist(),
                            last_minus_first=float(group[-1] - group[0]),
                            adjusted_delta=float(adjusted[-1] - adjusted[0]),
                            days_lower=int((d < 0.).sum()), days_higher=int((d > 0.).sum()))
    result["median_living"] = np.median(y[:, 0].reshape(5, -1), axis=1).tolist()
    return result


def network(ids):
    """Snapshot contacts only. A peer can appear in both agents' contact lists."""
    n = len(ids)
    if (ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer)
            or (ids < -1).any() or (ids >= n).any()):
        raise ValueError("Invalid contact slots")
    who, slot = np.where(ids >= 0)
    other = ids[who, slot].astype(np.int64)
    keys = who * n + other
    if (who == other).any() or np.unique(keys).size != keys.size:
        raise ValueError("Self-reference or duplicate")
    degree = np.bincount(who, minlength=n)
    returning = np.isin(other * n + who, keys)
    mutual = np.bincount(who[returning], minlength=n)
    early = np.bincount(who[other < who], minlength=n)
    return dict(known=quintiles(degree).tolist(), reciprocal=quintiles(mutual).tolist(),
                earlier=quintiles(early).tolist(), later=quintiles(degree - early).tolist())


def evaluate(folder, cfg):
    f = folder / "verified.json"
    rec = json.loads(f.read_bytes())
    config = asdict(cfg)
    if (stock_config(rec["config"]) != config or rec["cycles"] != 500
            or not rec.get("decisions") or cfg.active_acquaintances != cfg.acquaintances):
        raise ValueError("Need complete private trials with all available contacts")
    panel = read_panel(folder, rec["outcomes"], 500, cfg.population)
    talents, checkpoints = None, {}
    for when in (40, 150, 300, 490, 500):
        root = folder / f"state_{when}" if when < 500 else folder
        meta = json.loads((root / "checkpoint_latest.json").read_bytes())
        if meta["cycle"] != when or stock_config(meta["config"]) != config:
            raise ValueError("Wrong saved state")
        path = root / "checkpoint_latest.npz"
        with np.load(path, allow_pickle=False) as fields:
            t = fields["state__talent_mask"]
            if talents is None:
                talents = t
            np.testing.assert_array_equal(t, talents)
            peers = fields["state__friend_id"]
            if peers.shape != (cfg.population, cfg.acquaintances) or t.shape != cfg.agent_good_shape:
                raise ValueError("Wrong population")
            contacts = network(peers)
            contacts["best_efficiency"] = quintiles(fields["state__efficiency"].max(axis=1)).tolist()
            contacts["merchant_goods"] = quintiles((fields["state__role"] == 11).sum(axis=1)).tolist()
        checkpoints[when] = contacts
    return dict(verified=digest(f), innate=quintiles(talents.sum(axis=1)).tolist(),
                checkpoints=checkpoints, windows={f"{a}-{b}": position(panel, talents, a, b)
                for a, b in ((1, 50), (51, 100), (101, 200), (201, 300), (301, 400),
                             (401, 500), (101, 500))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _worker_setup(8)
    results = {}
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                key = f"{seed}_{arm}"
                if key in results:
                    raise ValueError("Repeated trial")
                results[key] = evaluate(args.root / key, configuration(seed, arm))
                row = results[key]["windows"]["101-500"]
                print(key, *(round(row[name]["adjusted_delta"], 5)
                             for name in ("living", "log_living", "missed", "fixed")))
        _atomic_write_json(args.out, dict(script=digest(Path(__file__)), trials=results, note=(
            "Agent ID order throughout, fifths with equal populations. Raw averages over "
            "person-periods. Median of per-person averages. Adjustment: group intercepts in "
            "a linear projection on centered innate flags, one per good. Network and best "
            "efficiency are descriptive snapshots after the cycle, not controls or exposures. "
            "No assignment intervention or independent-period inference.")))
