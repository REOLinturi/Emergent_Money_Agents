"""Separate essential self-supply, trained production and residual work after trade.

Diagnostics only. Use the skill, storage limit and ask in force during the turn.
No future quote, chosen product or aggregate is fed to any economic decision.
"""
from collections import Counter
import numpy as np

from scripts.price_material_audit import allocation

F = np.float32
EPS = F(1e-6)


def classify(talent, ask, speed, before, limit, other):
    """What if the producer still had time after its trained production?

    No price-index test can bind when the shelf itself has no room. A
    nonnegative index at zero is eligible (Rust breaks ties toward the
    later product). Keep real gaps near the unit threshold separate.
    """
    cap = (limit.astype(float)-before).astype(F)
    margin = speed - F(1.)/np.maximum(ask,EPS)
    above = talent & (margin>=F(0))
    open_first = talent & (cap>1.)
    room_end = cap.astype(float)-np.where(talent,other,0.)
    # Multiple f32 production entries can be combined in reported total.
    allowance = 1.e-5+2.e-6*np.maximum(other,0.)
    left = talent & (room_end>1.+allowance)
    labels = {
        "no_talent":~talent.any(axis=1),
        "no_capacity":talent.any(axis=1)&~left.any(axis=1),
        "not_profitable":left.any(axis=1)&~(left&above).any(axis=1),
        "still_viable":(left&above).any(axis=1),
    }
    if not np.all(sum(m.astype(int) for m in labels.values())==1):
        raise ValueError("Nonexclusive limits")
    return labels,open_first&above


def prior_groups(history):
    """Fixed memberships from the 20 full periods preceding the labour sample."""
    if history.ndim!=2 or len(history)!=20 or history.shape[1]%10 or history.shape[1]<10:
        raise ValueError("Need twenty periods and exact tenths")
    if not np.isfinite(history).all() or np.min(history)<0:
        raise ValueError("Bad living standard")
    prior = history.mean(axis=0,dtype=float)
    order = np.argsort(prior,kind="stable")
    decile = len(prior)//10
    crossing = [bool(prior[order[i]]==prior[order[i-1]]) for i in (decile,9*decile)]
    return dict(bottom=order[:decile],middle=order[decile:-decile],top=order[-decile:]),crossing


def by_group(groups,budget,fields):
    result = {}
    for label,idx in groups.items():
        obs = {k:float(v[idx].mean(dtype=float)) for k,v in fields.items()}
        for k in ("own","trained","fallback","top","units","gap_time","covered_by_trade"):
            obs[k] /= budget
        result[label] = obs
    return result


def diagnose(c, old, target, s, t, *, sample=None):
    """Call after prepare has reconstructed passive sales and the true opening."""
    if c.initial_efficiency!=1. or c.price_hike<1. or c.legacy_extra_demand_round:
        raise ValueError("Unexpected fallback productivity or production rules")
    speed = np.maximum(old["efficiency"],EPS)
    budget = F(c.cycle_time_budget)
    trained = s.talent_mask>0
    if not np.all(speed[~trained]==1.):
        raise ValueError("Unexpected untrained efficiency")
    taken = np.minimum(old["stock"],target)
    before = old["stock"] - taken
    gap = target-taken.astype(F)
    if sample is not None:
        initial_work = (gap/speed).sum(axis=1,dtype=float)
    direct = ~t["inventory"]
    a = t["actor"][direct]
    x = t["x"][direct]
    y = t["y"][direct]
    np.subtract.at(before,(a,y),t["y_gross"][direct])
    np.subtract.at(gap,(a,x),t["x_net"][direct].astype(F))
    if (before < -1.e-6).any():
        raise ValueError("More contributed than available for a direct purchase")
    before = before.clip(min=0.)
    if sample is not None:
        direct_work = (np.maximum(gap,0.)/speed).sum(axis=1,dtype=float)
    if c.experimental_consumption_rule=="proportional":
        mask = gap[a,x]<F(c.min_trade_quantity)
        gap[a[mask],x[mask]] = 0.
    gap = gap.clip(min=0.)
    own,_,_,_,spent = allocation(gap,s.base_need,target,speed,budget,
                                 c.experimental_consumption_rule=="baseline")
    np.testing.assert_allclose(gap-own,s.need,rtol=3e-6,atol=2e-5)
    amount = s.produced_this_period.astype(float)
    other = amount-own
    if np.any(other< -1.e-5-2.e-6*amount):
        raise ValueError("Own supply exceeds production")
    other = np.maximum(other,0.)
    skill = np.where(trained,other,0.)
    fallback = np.where(trained,0.,other).sum(axis=1)
    labels,could = classify(trained,old["sales_price"],speed,before,old["stock_limit"],other)
    # This identity follows from the real settlement order. Fallback only
    # applies to untrained goods, after the inventory trades. Any usable
    # trained opportunity left when spending time on fallback needs review.
    work = (skill/speed).sum(axis=1)
    top = (skill/speed).max(axis=1)
    excess = work+spent+fallback-float(budget)
    if np.max(excess)>1.e-5*float(budget):
        raise ValueError("Allocated work exceeds the time budget")
    room = np.maximum(old["stock_limit"].astype(float)-before,0.)
    if np.any(skill>room+1.e-5+2.e-6*amount):
        raise ValueError("Trained production exceeded its available space")
    capacity = (np.where(could,room,0.)/speed).sum(axis=1)
    high = speed>=F(10.)
    f = fallback>1.
    if sample is not None:
        # The trade saving is own work displaced, NOT net gain or payment cost.
        sample.update(own=spent,trained=work,fallback=fallback,top=top,
            units=amount.sum(axis=1),no_slot=~could.any(axis=1),
            high_time=top>=.90*budget,opening_skill=speed.max(axis=1),
            gap_time=initial_work,covered_by_trade=initial_work-direct_work,
            living=(target.astype(float)-s.need).sum(axis=1)/s.base_need.sum(axis=1,dtype=float),
            missed=s.need.sum(axis=1,dtype=float)>.01*target.sum(axis=1,dtype=float))
    out = Counter(
        n=len(s.stock),total=float(budget)*len(s.stock),own=float(spent.sum()),
        trained=float(work.sum()),fallback=float(fallback.sum()),trained_top=float(top.sum()),
        concentrated=int((top>=.90*budget).sum()),high_time=float((skill[high]/speed[high]).sum()),
        high_capacity=float((room[high&could]/speed[high&could]).sum()),
        trained_units=float(skill.sum()),units=float(amount.sum()),used_fallback=int(f.sum()),
        no_slot=int((~could.any(axis=1)).sum()),room_lt_tenth=int((capacity<.10*budget).sum()),
        room_full_time=int((capacity>=budget).sum()),
        viable_after_with_fallback=int((f&labels["still_viable"]).sum()),
    )
    for k,m in labels.items():
        out["fallback_"+k] = float(fallback[m].sum())
        out["people_"+k] = int((m&f).sum())
    return out


def ratios(stats):
    n,t = stats["n"],stats["total"]
    f = stats["fallback"]
    return dict(
        **{k:stats[k]/t for k in ("own","trained","trained_top","fallback","high_time")},
        **{k:stats[k]/n for k in ("concentrated","used_fallback","no_slot","room_lt_tenth","room_full_time")},
        **{k:stats["fallback_"+k]/f if f else None
           for k in ("no_talent","no_capacity","not_profitable","still_viable")},
        trained_rate=stats["trained_units"]/stats["trained"] if stats["trained"] else None,
        output_per_budget=stats["units"]/t)
