"""Audit 50 actual choices and short-run outcomes, without alternative trades."""
import json

import numpy as np

from scripts.acceptance_history import digest
from scripts.price_ladder import rungs
from scripts.price_network_accounts import account

HORIZON = 4
FIELDS = ("living", "target", "fixed", "volume", "production", "income", "assets", "output")


def read_records(folder, start, end):
    info = json.loads((folder/"complete.json").read_bytes())
    pieces = {key: [] for key in FIELDS}
    first = start
    for last in sorted(map(int, info["blocks"])):
        if not start <= last <= end:
            continue
        path = folder / f"block_{last}.npz"
        if digest(path) != info["blocks"][str(last)][path.name]:
            raise ValueError(f"{path}: inconsistent household history")
        with np.load(path, allow_pickle=False) as data:
            for field in FIELDS:
                x = data[field]
                if (x.ndim != 2 or x.shape[0] != last-first+1 or not np.isfinite(x).all()
                        or x.shape[1] != 10000):
                    raise ValueError("Unbalanced household block")
                pieces[field].append(x)
        first = last+1
    if first != end+1 or end < start:
        raise ValueError("Missing complete household blocks")
    return {key: np.concatenate(rows) for key, rows in pieces.items()}


def check_actual(e, opening, trades, saved, index):
    measured, _ = account(e.config, e.state, opening, trades)
    for key in FIELDS:
        np.testing.assert_array_equal(measured[key], saved[key][index],
                                      err_msg=f"{key} after turn {e.cycle}")


def spread(values):
    q = np.quantile(values, [.1, .5, .9])
    return dict(mean=float(values.mean()), p10=float(q[0]), median=float(q[1]), p90=float(q[2]))


def cohort(saved, mask):
    """Compare within-person means, not daily cross-sectional rankings."""
    count = int(mask.sum())
    if not count:
        return None
    cols = {k: v[:, mask] for k, v in saved.items()}
    y, x = cols["living"], cols["target"]
    short = y < .99*x
    midpoint = len(y)//2
    return dict(people=count, any_miss=float(short.any(axis=0).mean()),
                every_miss=float(short.all(axis=0).mean()), miss=float(short.mean()),
                any_deep=float((y < .8*x).any(axis=0).mean()),
                indicators={k: spread(v.mean(axis=0)) for k, v in cols.items()},
                shifts={k: spread(v[midpoint:].mean(axis=0)-v[:midpoint].mean(axis=0))
                        for k, v in cols.items()})


def outcome(values, flag):
    if not flag.any():
        return None
    return dict(turns=int(flag.sum()), people=int(flag.any(axis=0).sum()),
                **{k: float(x[flag].mean(dtype=float)) for k, x in values.items()})


def follow(saved, decisions):
    """One current turn and exactly four subsequent turns, no right censoring."""
    y, target = saved["living"], saved["target"]
    old, new = decisions["level"], decisions["next_level"]
    if (y.ndim != 2 or len(y) <= HORIZON or y.shape[1] == 0
            or set(saved) != set(FIELDS) or any(t.shape != y.shape or not np.isfinite(t).all()
                                                for t in (*saved.values(), *decisions.values()))
            or np.any(y < .9999) or np.any(y > target + 1.e-6)
            or not np.array_equal(old[1:], new[:-1])):
        raise ValueError("Unaligned target and consumption records")
    fixed = np.all(old == new, axis=0)
    landed = old[0] == new[-1]
    focal = old[0] == rungs()[64]
    masks = dict(all=np.ones_like(fixed), constant=fixed, constant64=fixed & focal,
                 constant_other=fixed & ~focal, moved=~fixed, returned=landed & ~fixed)
    classes = {k: cohort(saved, m) for k, m in masks.items()}

    # Compare against BOTH each period's actual aspiration and the original higher level.
    h = HORIZON
    bought = np.lib.stride_tricks.sliding_window_view(y, h+1, axis=0)
    wanted = np.lib.stride_tricks.sliding_window_view(target, h+1, axis=0)
    initial = wanted[:, :, 0]
    later = bought[:, :, 1:]
    failed = bought < .99*wanted
    start = new[:-h]
    values = dict(level=old[:-h], replacement=decisions["replacement"][:-h],
                  funded=decisions["covered"][:-h], first_miss=failed[:, :, 0],
                  later_miss=failed[:, :, 1:].any(axis=2), any_miss=failed.any(axis=2),
                  any_deep=(bought < .8*wanted).any(axis=2),
                  retained=later[:, :, -1] >= .99*initial,
                  sustained=later.min(axis=2) >= .99*initial,
                  sustained_all=bought.min(axis=2) >= .99*initial,
                  cut=(np.lib.stride_tricks.sliding_window_view(new, h+1, axis=0).min(axis=2) < start),
                  higher_end_target=wanted[:, :, -1] > 1.01*initial,
                  later_ratio=later[:, :, -1]/initial)
    rise = start > old[:-h]
    allowed = decisions["step_50_margin_50"][:-h]
    cap = decisions["blocked"][:-h]
    if np.any(allowed & cap) or np.any(rise & ~values["funded"]):
        raise ValueError("Impossible promotion evidence")
    groups = dict(all=rise, permitted=rise & allowed, denied=rise & ~allowed,
                  ceiling=rise & cap, headroom=rise & ~allowed & ~cap)
    # The first promotion is chosen once per person, not once per type of promotion.
    first = np.cumsum(rise, axis=0) == 1
    samples = dict(all={k: outcome(values, v) for k, v in groups.items()},
                   first={k: outcome(values, v & first) for k, v in groups.items()})
    return dict(days=len(y), people=y.shape[1], horizon=h, eligible_days=len(rise),
                cohorts=classes, promotions=samples)
