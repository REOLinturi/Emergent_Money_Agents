"""Observed demand, realized shortfalls and within-agent persistence; not price feedback."""
import numpy as np


def observed(c, state, elastic):
    if not c.basic_round_elastic or c.legacy_extra_demand_round:
        raise ValueError("Requires the single elastic consumption round")
    np.testing.assert_array_equal(state.market.previous_elastic_need,elastic)
    if not np.all(state.base_need>0):
        raise ValueError("Expected strictly positive needs")
    base = state.base_need
    levels = state.needs_level
    # Match the f32 activation threshold and arithmetic at need preparation.
    low = levels < np.float32(c.small_needs_increase)
    demand = base + (levels[:,None]-np.float32(1)).clip(min=0)*elastic
    demand[low] = base[low]
    delivered = np.maximum(demand.astype(float)-state.need,0)
    planned = demand.sum(axis=1,dtype=float)
    baseline = base.sum(axis=1,dtype=float)
    actual = delivered.sum(axis=1)
    if (actual > planned + 1.e-7).any() or not np.isfinite(actual).all():
        raise ValueError("Invalid unmet quantities")
    return dict(pre_threshold=low & (levels>1), mean=actual/baseline,
                fixed=(delivered/base).min(axis=1), target=planned/baseline,
                shortfall=np.maximum(0.,1.-actual/planned), failed=state.period_failure.copy())


def episode_stats(flag):
    """Individuals are columns, adjacent calendar periods are rows. Ends are censored."""
    n, people = flag.shape
    if n==0 or people==0:
        raise ValueError("Empty window")
    streak = np.zeros(people,dtype=int)
    longest = streak.copy()
    for row in flag:
        streak = (streak + 1) * row
        longest = np.maximum(longest,streak)
    days = flag.sum(axis=0)
    episodes = int(flag[0].sum() + (flag[1:] & ~flag[:-1]).sum())
    return dict(count=int(flag.sum()), share=float(flag.mean()),
                affected=int((days>0).sum()), half_or_more=int((days*2>=n).sum()),
                streak_3=int((longest>=3).sum()), longest=int(longest.max()),
                continuations=int((flag[1:] & flag[:-1]).sum()),
                at_risk=int(flag[:-1].sum()), episodes=episodes,
                left_edge=int(flag[0].sum()), right_edge=int(flag[-1].sum()))


def summarize(rows):
    if not rows:
        raise ValueError("Empty series")
    arrays = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    n, people = arrays["mean"].shape
    if people < 5 or any(x.shape!=(n,people) or not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Invalid panel")
    ls, fixed, targets, gap = (arrays[k] for k in ("mean","fixed","target","shortfall"))
    missing = gap > .01
    fixed_gap = fixed < .99
    cuts = targets[1:] < .8*targets[:-1]
    result = dict(periods=n, population=people,
                  shortfall=episode_stats(missing), below_baseline=episode_stats(fixed_gap),
                  failure=episode_stats(arrays["failed"]),
                  below_any_and_above_total=int((fixed_gap & (ls>=1.)).sum()),
                  pre_threshold=int(arrays["pre_threshold"].sum()),
                  severe_gap=int((gap>.2).sum()), gap_depth_sum=float(gap[missing].sum()),
                  deep_cuts=int(cuts.sum()), cuts_after_gap=int((cuts & missing[:-1]).sum()),
                  actual_drops=int((ls[1:]<.8*ls[:-1]).sum()))
    # Average within-period quantiles, like the macro series; do not pool households over time.
    for name,x in (("living",ls),("target",targets),("fixed",fixed),("gap",gap)):
        result[name] = dict(mean=float(x.mean()),median=float(np.median(x,axis=1).mean()),
                            p10=float(np.quantile(x,.10,axis=1).mean()),
                            p90=float(np.quantile(x,.90,axis=1).mean()))
    result["position"] = [dict(people=len(q),living=float(ls[:,q].mean()),target=float(targets[:,q].mean()),
                               shortfall=float(missing[:,q].mean()),below_baseline=float(fixed_gap[:,q].mean()))
                          for q in np.array_split(np.arange(people),5)]
    return result
