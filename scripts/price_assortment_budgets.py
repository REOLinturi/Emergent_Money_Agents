"""Audit one private lifestyle decision at a time, never settle a hypothetical trade."""
import numpy as np

from scripts.price_material_audit import flows
from scripts.price_network_stats import tails
from scripts.price_welfare_audit import fill_cost

F = np.float32
EPS = F(1e-6)
INITIAL = ("needs_level","purchase_price","recent_purchases","period_failure")


def choices(c, previous, debt, failed, replacement, spare, current, extra):
    """Use exactly the scalar f32 comparisons, not a division by an approximate target."""
    threshold = F(c.lifestyle_promotion_threshold)
    time = F(c.cycle_time_budget)
    if not F(1.) < threshold < F(c.max_needs_increase):
        raise ValueError("Unexpected promotion threshold")
    up = previous*F(c.small_needs_increase)
    down = previous*F(c.small_needs_reduction)
    cut = previous*F(c.max_needs_reduction)
    if np.any(replacement<=EPS) or np.any(previous<1):
        raise ValueError("A positive replacement basket is required")
    ratio = (replacement+spare)/replacement
    hard = failed | (ratio < F(c.max_needs_reduction))
    reset = debt.astype(float) < -float(time)
    keep = ~failed & (current>=0.)
    # For A, a 50% surplus and a 5% surplus both trigger only one small increase.
    a = np.where(hard, cut, np.where(ratio>threshold, up, down))
    pause = np.where(keep, np.maximum(a,previous), a)
    v = np.where(keep, np.where(extra>=0.,up,previous), a)
    # This sensitivity changes just the promotion threshold, not the crash rule.
    scaled = np.where(hard,cut,np.where((time+spare)/time>threshold,up,down))

    def bounded(value):
        return np.maximum(F(1.), np.where(reset,F(1.),value))

    return dict(a=bounded(a),p=bounded(pause),v=bounded(v),t=bounded(scaled),
                blocked=(replacement+time)/replacement<=threshold,
                hard=hard, reset=reset, free=~failed & ~reset)


def shadow(c, pre, base, elasticity, trades):
    """Reconstruct opening position, including earlier actors and excluding later actors."""
    policy = c.experimental_surplus_rule
    if policy not in ("buffer","stocked"):
        raise ValueError("Unmatched promotion rule")
    old, purchases = pre["needs_level"], pre["recent_purchases"].copy()
    speed = np.maximum(pre["efficiency"],EPS)
    time = F(c.cycle_time_budget)
    if (base.shape!=speed.shape or old.shape!=(base.shape[0],) or pre["stock"].dtype!=np.float64
            or any(t.dtype!=np.float32 for t in (purchases,old,base,elasticity,speed))):
        raise ValueError("Different opening precision")
    _,stock = flows(pre["stock"],trades)
    earlier = trades["actor"]<trades["peer"]
    np.add.at(purchases, (trades["peer"][earlier],trades["y"][earlier]),trades["y_net"][earlier].astype(F))
    present = base+(old[:,None]-F(1))*elasticity
    low = old<F(c.small_needs_increase)
    present[low] = base[low]
    proposed = base+(old[:,None]*F(c.small_needs_increase)-F(1))*elasticity
    padded = proposed+(F(c.lifestyle_promotion_threshold)-F(1))*present

    def spare_after(wanted):
        gap = (wanted.astype(float)-stock).clip(min=0.).astype(F)
        result = np.full_like(old,time)
        for g in range(c.goods):
            result -= gap[:,g]/speed[:,g]
        return result

    current, spare, extra = map(spare_after, (present,proposed,padded))
    own = present/speed
    paid = fill_cost(present,pre["purchase_price"],speed,purchases*F(1.-c.activity_discount))
    replacement = np.cumsum(paid,axis=1,dtype=F)[:,-1]
    d = choices(c,old,pre["period_time_debt"],pre["period_failure"],replacement,spare,current,extra)
    missing = (stock<proposed).any(axis=1)
    if (np.any(current<spare) or np.any(spare<extra)
            or np.any((d["a"]>old)&d["blocked"]) or np.any((d["v"]>old)&(spare<0.))):
        raise ValueError("Nonmonotone basket feasibility")
    d.update(old=old, replacement=replacement.astype(float)/time,
             own=own.sum(axis=1,dtype=float)/time,
             uncovered=1.-spare.astype(float)/time, affordable=spare>=0.,
             keepable=current>=0., padded=extra>=0., stocked=~missing,
             prior_failed=pre["period_failure"], shortage=(spare<0.) & d["free"])
    d["actual"] = d["a" if policy=="buffer" else "v"]
    return d


def aggregate(frames):
    """Pool equal-sized person-turns. Bottom/top are re-formed daily, splitting boundary ties."""
    if not frames:
        raise ValueError("Empty budget panel")
    d = {k:np.stack([r[k] for r in frames]) for k in frames[0]}
    n, size = d["old"].shape
    if any(v.shape!=(n,size) or not np.isfinite(v).all() for v in d.values()):
        raise ValueError("Unmatched budget panel")
    old, a, p, v, t = (d[k] for k in ("old","a","p","v","t"))
    weights = {"all":np.ones_like(old,dtype=float),
               "bottom":np.array([tails(x) for x in old]),"top":np.array([tails(-x) for x in old])}
    fields = {k:d[k] for k in ("old","replacement","own","uncovered","affordable","keepable",
                                "padded","stocked","prior_failed","shortage","hard","reset","blocked")}
    for name in ("a","p","v","t","actual"):
        fields[name+"_up"] = d[name]>old
        fields[name+"_same"] = d[name]==old
        fields[name+"_down"] = d[name]<old
    fields.update(
        effective_block=d["blocked"] & d["affordable"] & d["free"],
        stocked_block=d["blocked"] & d["stocked"] & d["free"],
        funded_miss=(a<=old) & d["affordable"] & d["free"],
        affordable_cut=(a<old) & d["keepable"] & d["free"],
        cut_to_hold=(a<old) & (p==old), hold_to_up=(p==old) & (v>old),
        up_to_hold=(p>old) & (v==old),
        extra_with_T=(a<=old) & (t>old), lost_with_T=(a>old) & (t<=old),
        actual_up_full=(d["actual"]>old)&d["stocked"],
        actual_up_not_funded=(d["actual"]>old)&~d["affordable"],
        actual_hard_cut=(d["actual"]<=.8*old)&(d["actual"]<old),
        actual_cut_after_failure=(d["actual"]<=.8*old)&(d["actual"]<old)&d["prior_failed"])
    out = {}
    for group, w in weights.items():
        total = float(w.sum())
        out[group] = {k:float((v*w).sum()/total) for k,v in fields.items()}
    individuals = dict(days_blocked=np.mean(d["blocked"],axis=0),
                       effective_block=np.mean(fields["effective_block"],axis=0))
    return dict(turns=size*n,days=n,n=size,groups=out,
                counts={k:int(x.sum()) for k,x in fields.items() if x.dtype==np.bool_},
                individuals={k:dict(ever=int((v>0).sum()),half=int((v>=.5).sum()),
                                    always=int((v==1.).sum())) for k,v in individuals.items()})
