"""Shadow choices for the price of maintaining a lifestyle; never change a decision."""
from dataclasses import replace

import numpy as np

from scripts.price_assortment_budgets import EPS, F, shadow
from scripts.price_material_audit import flows

STEPS = (5., 2.5, 1.)
RATES = (5., 2.5, 1.)


def labels():
    return {(raise_by, reserve): "step_%02d_margin_%02d" % (10*raise_by, 10*reserve)
            for raise_by in STEPS for reserve in RATES}


def rungs(steps=140):
    ladder = np.ones(steps+1, dtype=F)
    for k in range(steps):
        ladder[k+1] = ladder[k]*F(1.05)
    return ladder


def funded(speed, stock, target, time):
    """Match the order of the single-precision test in Rust."""
    gap = (target.astype(float)-stock).clip(min=0.).astype(F)
    balance = np.full(len(gap), time, dtype=F)
    for g in range(gap.shape[1]):
        balance -= gap[:, g]/speed[:, g]
    return balance


def alternatives(cost, margins, free):
    if (set(margins) != set(STEPS) or np.any(cost <= 0.) or cost.dtype != F
            or free.shape != cost.shape or free.dtype != bool or not np.isfinite(cost).all()
            or any(t.shape != cost.shape or t.dtype != F or not np.isfinite(t).all()
                   for t in margins.values())):
        raise ValueError("Invalid resource check")
    outcomes = {}
    for (step, reserve), key in labels().items():
        outcomes[key] = free & ((cost + margins[step])/cost > F(1.+reserve/100))
    for k in range(1, len(STEPS)):
        if np.any(margins[STEPS[k]] < margins[STEPS[k-1]]):
            raise ValueError("A smaller next basket required more resources")
    return outcomes


def evaluate(c, pre, s, t, elasticity):
    if c.lifestyle_promotion_threshold != 1.05 or c.small_needs_increase != 1.05:
        raise ValueError("Wrong baseline for the ladder study")
    rule = {"pause":"p", "stocked":"v", "buffer":"a"}[c.experimental_surplus_rule]
    check = shadow(replace(c, experimental_surplus_rule="buffer"), pre, s.base_need, elasticity, t)
    np.testing.assert_array_equal(check[rule], s.needs_level)
    old, time = check["old"], F(c.cycle_time_budget)
    _, stock = flows(pre["stock"], t)
    speed = np.maximum(pre["efficiency"], EPS)
    remaining = {}
    for step in STEPS:
        quantity = s.base_need + (old[:, None]*F(1.+step/100)-F(1.))*elasticity
        remaining[step] = funded(speed, stock, quantity, time)
    np.testing.assert_array_equal(1.-remaining[5.].astype(float)/time, check["uncovered"])
    outcomes = alternatives((time*check["replacement"]).astype(F), remaining, check["free"])
    np.testing.assert_array_equal(outcomes["step_50_margin_50"], check["p"] > old)
    np.testing.assert_array_equal(outcomes["step_50_margin_50"], check["a"] > old)
    return dict(level=old, next_level=s.needs_level.copy(), free=check["free"],
                replacement=check["replacement"], expense=check["uncovered"],
                covered=check["free"] & check["affordable"],
                stocked=check["free"] & check["stocked"],
                ceiling=check["free"] & check["blocked"], blocked=check["blocked"],
                padded=check["v"]>old, **outcomes)


def panel(records, select):
    level = records["level"]
    chosen = np.count_nonzero(select)
    if not chosen:
        return None
    if select.dtype != bool or select.shape != level.shape:
        raise ValueError("Invalid cohort")
    people = select.sum(axis=0)
    stats = dict(turns=int(chosen), people=int((people>0).sum()),
                 at_least_half=int((people*2>=len(level)).sum()), all=int((people==len(level)).sum()))
    left = records["next_level"]
    extra = dict(rise=left>level, unchanged=left==level, cut=left<level,
                 ceiling_funded=records["ceiling"] & records["covered"],
                 ceiling_full=records["ceiling"] & records["stocked"])
    for key, arr in {**records, **extra}.items():
        stats[key] = float(arr[select].mean(dtype=float))
    for k in ("replacement", "expense"):
        stats[k+"_quantiles"] = np.quantile(records[k][select], [.1,.5,.9]).tolist()
    return stats


def analyze(days):
    if not days or any(day.keys()!=days[0].keys() for day in days):
        raise ValueError("Incomplete price ladder")
    data = {k:np.stack([day[k] for day in days]) for k in days[0]}
    level, updated = data["level"], data["next_level"]
    if (level.shape != updated.shape or level.ndim != 2 or not np.array_equal(updated[:-1], level[1:])
            or not np.isfinite([level,updated]).all() or min(updated.min(),level.min()) < 1.):
        raise ValueError("Not a continuous target history")
    grid = rungs()
    focal = grid[64]
    exposure = level == focal
    distance = np.searchsorted(grid, level).clip(max=len(grid)-1)
    exact_grid = grid[distance] == level
    modes = []
    for row in level:
        levels, counts = np.unique(row, return_counts=True)
        a = int(counts.argmax())
        modes.append(dict(peak=float(levels[a]), share=float(counts[a]/len(row)), distinct=len(levels)))
    stationary = (updated == level).all(axis=0)
    cohorts = dict(all=np.ones_like(level,bool), grid=exact_grid, focal=exposure,
                   lower=level==grid[63], higher=level==grid[65],
                   stayed=np.broadcast_to(stationary, level.shape),
                   stayed_focal=np.broadcast_to(stationary & exposure.all(axis=0), level.shape),
                   held_focal=exposure & (updated==level), held=updated==level)
    return dict(first=float(focal), grid_indices=[63,64,65], modes=modes,
                counts=dict(ever_focal=int(exposure.any(axis=0).sum()),
                            start=int(exposure[0].sum()), end=int((updated[-1]==focal).sum()),
                            left=int((exposure[0] & (updated[-1]!=focal)).sum()),
                            arrived=int((~exposure[0] & (updated[-1]==focal)).sum())),
                samples={k:panel(data, v) for k,v in cohorts.items()})
