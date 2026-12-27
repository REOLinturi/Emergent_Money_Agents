"""One-decision shadows only: inventory cap and the vintage of the achieved basket."""
import numpy as np

from emergent_money.config import BUFFER_RULES, PROPOSAL_RULES

F = np.float32
EPS = F(1e-6)


def opening(s):
    prior = {} if s.price_observations is None else {
        "pending":s.price_observations[...,0].copy(),
        "passive_history":s.price_observations[...,-1].copy()}
    return prior | {key:getattr(s,key).copy() for key in
            ("recent_sales","recent_purchases","stock","needs_level","purchase_price","sales_price",
             "sold_this_period","sold_last_period","purchased_last_period","efficiency","period_time_debt","period_failure",
             "stock_limit")}


def local_uses(excess, own_need, own_cost, sales, ask, discount):
    """Two competing uses of a nonnegative lot. Never add two values for the same unit."""
    own = np.minimum(excess,own_need)*own_cost
    turnover = np.minimum(excess,sales*F(1.-discount))*ask
    return np.maximum(own,turnover)


def fill_cost(gap, bid, efficiency, seen):
    """Cost of an observed quantity at no more than self-production, then own work."""
    buy = np.minimum(seen, gap)
    return np.where(bid >= F(1.)/efficiency, gap/efficiency,
                    buy*bid + (gap-buy)/efficiency)


def prepare(c, old, base, elasticity, t):
    # Only the peers of earlier actors have traded by the time they set their needs.
    a,b,x,y = (t[k] for k in ("actor","peer","x","y"))
    passive = a < b
    peer = b[passive]
    out, inc = (peer,x[passive]),(peer,y[passive])
    sx, sy = t["x_gross"][passive], t["y_net"][passive]
    now = np.zeros_like(base)
    np.add.at(now,out,sx.astype(F))
    policy = getattr(c,"experimental_surplus_rule","legacy")
    if policy in ("passive","bounded"):
        current = old["pending"].copy()
        np.add.at(current,out,sx)
        observed = current-old["passive_history"]
        expected_memory = current
    else:
        expected_memory = None
    sales, purchases = old["recent_sales"], old["recent_purchases"]
    np.add.at(sales,out,sx.astype(F))
    np.add.at(purchases,inc,sy.astype(F))
    # Interleave + and - for stock exactly in transaction order, not as two totals.
    stock = old["stock"]
    np.add.at(stock,(peer.repeat(2),np.column_stack((x[passive],y[passive])).ravel()),
              np.column_stack((-sx,sy)).ravel())
    if (stock<0).any():
        raise ValueError("Negative reconstructed opening stock")
    levels = old["needs_level"]
    need = base + (levels[:,None]-F(1)).clip(min=0)*elasticity
    debit = (stock-(need*F(c.max_needs_increase)).astype(float)).astype(F)
    cap = F(c.stock_limit_multiplier)*((now-old["sold_last_period"])+need)
    bid, ask = old["purchase_price"],old["sales_price"]
    eff = np.maximum(old["efficiency"],EPS)
    deficit = np.where(old["purchased_last_period"] > -debit, debit*bid, debit/eff)
    own_need = need*F(c.max_needs_increase)
    own_cost = np.minimum(bid,F(1)/eff)
    owned = np.minimum(debit,own_need)*own_cost
    valued = np.where(debit < 0, deficit, np.where(sales>debit, np.minimum(debit,cap)*ask, owned))
    negative = (debit>=0) & (sales>debit) & (cap<0)
    changed = np.where(negative,F(0),valued)
    uses = np.where(debit<0,deficit,local_uses(debit,own_need,own_cost,sales,ask,c.activity_discount))
    # Add a minimum lot, keeping all prices and observed history fixed.
    added = debit + F(c.min_trade_quantity)
    extra = np.where(sales>added,np.minimum(added,cap.clip(min=0))*ask,
                     np.minimum(added,own_need)*own_cost)
    declines = (debit>=0) & (extra < changed)
    if np.any((debit>=0) & (local_uses(added,own_need,own_cost,sales,ask,c.activity_discount)<uses)):
        raise ValueError("An extra lot lowers the value under the local rule")
    local = np.where((debit>=0) & (sales>debit),
                     np.minimum(debit,old["stock_limit"].clip(min=0))*ask, valued)
    carry = old["sold_this_period"]-old["sold_last_period"]
    if (carry < 0).any():
        raise ValueError("Closing sales missing from calendar total")
    carried = F(c.stock_limit_multiplier)*((now+carry-old["sold_last_period"])+need)
    later = np.where((debit>=0)&(sales>debit),np.minimum(debit,carried)*ask,valued)
    combined = np.where((debit>=0)&(sales>debit),np.minimum(debit,carried.clip(min=0))*ask,valued)
    if np.any((changed<0) & (debit>=0)):
        raise ValueError("Unexpected negative value outside of the cap")
    costs = np.where(purchases>need,bid*need,need/eff)
    # Match the Rust scalar accumulation (not NumPy's pairwise reduction).
    budget = F(c.cycle_time_budget)
    total = np.zeros_like(levels)
    wealth = np.full_like(levels,budget)
    alternative = wealth.copy()
    stocked = wealth.copy()
    personal = wealth.copy()
    full, both = wealth.copy(),wealth.copy()
    for i in range(c.goods):
        total += costs[:,i]
        wealth += valued[:,i]
        alternative += changed[:,i]
        stocked += local[:,i]
        personal += uses[:,i]
        full += later[:,i]
        both += combined[:,i]

    def choice(w,gradual=False,reserve=total,steady=False):
        level = np.divide(reserve+w,reserve,out=np.ones_like(total),where=reserve>EPS)
        debt = old["period_time_debt"].astype(float)
        # Compare f32 inputs promoted to f64 only where the Rust path does.
        increase = F(c.max_needs_increase)
        big = (debt>(1.-float(increase))*float(budget)) & (level>increase)
        down = old["period_failure"] if steady else (
            (level<F(c.max_needs_reduction)) | old["period_failure"])
        factor = np.where(down,F(c.max_needs_reduction),
                          np.where(big,F(c.small_needs_increase) if gradual else increase,
                                   np.where(level>F(c.lifestyle_promotion_threshold),
                                    F(c.small_needs_increase),F(c.small_needs_reduction))))
        result = np.maximum(F(1),factor*levels)
        result[debt < -float(budget)] = F(1)
        return result

    actual, alt, shelf = choice(wealth),choice(alternative),choice(stocked)
    selected = actual
    if policy in ("passive","bounded"):
        bound = F(c.stock_limit_multiplier)*(observed.astype(F)+need)
        if policy=="bounded":
            bound = bound.clip(min=0)
        revised = np.where((debit>=0)&(sales>debit),np.minimum(debit,bound)*ask,valued)
        net = np.full_like(levels,budget)
        for i in range(c.goods):
            net += revised[:,i]
        selected = choice(net)
        old["observed_between"] = expected_memory
    elif policy=="clamp":
        selected = alt
    elif policy=="uses":
        selected = choice(personal)
    elif policy in ("ready","working","gradual","gradual-working"):
        if policy.endswith("working"):
            stock = (stock-(sales*F(1.-c.activity_discount)).astype(float)).clip(min=0.)
        balance = (stock-own_need.astype(float)).astype(F).clip(max=0)
        costs = np.where(old["purchased_last_period"]>-balance, balance*bid, balance/eff)
        net = np.full_like(levels,budget)
        for i in range(c.goods):
            net += costs[:,i]
        selected = choice(net,policy.startswith("gradual"))
    elif policy in PROPOSAL_RULES:
        trial = base+(levels[:,None]*F(c.small_needs_increase)-F(1))*elasticity
        margin = (stock-trial.astype(float)).astype(F)
        gap = (-margin).clip(min=0.)
        weight = F(1.-c.activity_discount)
        if policy=="modest":
            charge = np.where(old["purchased_last_period"]>gap,gap*bid,gap/eff)
        elif policy in ("self-funded",*BUFFER_RULES):
            charge = gap/eff
        else:
            charge = fill_cost(gap,bid,eff,purchases*weight)
        if policy=="turnover":
            charge -= np.minimum(margin.clip(min=0.),sales*weight)*ask
        net = np.full_like(levels,budget)
        for i in range(c.goods):
            net -= charge[:,i]
        denominator = total if policy in ("modest","split","cover") else np.full_like(levels,budget)
        if policy in ("buffer","pause","staged","stocked"):
            present = need.copy()
            inactive = levels<F(c.small_needs_increase)
            present[inactive] = base[inactive]
            replacement = fill_cost(present,bid,eff,purchases*weight)
            denominator = np.cumsum(replacement,axis=1,dtype=F)[:,-1]
        selected = choice(net,True,denominator,policy=="steady")
        if policy in ("pause","staged","stocked"):
            def spare(wants):
                missing = (wants.astype(float)-stock).clip(min=0.).astype(F)
                remaining = np.full_like(levels,budget)
                for j in range(c.goods):
                    remaining -= missing[:,j]/eff[:,j]
                return remaining
            # A failed previous period still forces a cut, and excessive debt
            # still forces the minimum. Otherwise never cut an affordable level.
            debt = old["period_time_debt"].astype(float)
            keep = (spare(present)>=0.) & ~old["period_failure"] & (debt>=-float(budget))
            selected[keep] = np.maximum(selected[keep],levels[keep])
            if policy=="stocked":
                padded = trial+(F(c.lifestyle_promotion_threshold)-F(1))*present
                selected[keep] = np.where(spare(padded)[keep]>=0.,
                                          levels[keep]*F(c.small_needs_increase),levels[keep])
            if policy=="staged":
                step = F(c.max_needs_increase)
                large = base+(levels[:,None]*step-F(1)).clip(min=0.)*elasticity
                stock_ratio = np.divide(denominator+spare(large),denominator,
                                        out=np.ones_like(levels),where=denominator>EPS)
                quick = keep & (debt>(1.-float(step))*float(budget)) & (stock_ratio>step)
                selected[quick] = levels[quick]*step
    elif policy!="legacy":
        raise ValueError(f"Unknown surplus policy {policy}")
    plus_late, joint = choice(full),choice(both)
    own_use = choice(personal)
    if (alt<actual).any():
        raise ValueError("Nonmonotone response to nonnegative surplus")
    affected = negative.any(axis=1)
    return selected,dict(persons=len(levels), negative_cells=int(negative.sum()),
        positive_excess_negative_value=int((negative & (debit>0)).sum()),
        negative_persons=int(affected.sum()), changing_target=int((actual!=alt).sum()),
        positive_cells=int((debit>=0).sum()),
        extra_lot_devalues=int(declines.sum()),
        extra_lot_cost=float((changed-extra)[declines].astype(float).sum()),
        use_up=int((own_use>actual).sum()), use_down=int((own_use<actual).sum()),
        use_vs_clamp_up=int((own_use>alt).sum()), use_vs_clamp_down=int((own_use<alt).sum()),
        use_target_sum=float(own_use.astype(float).sum()),
        avoid_down=int(((actual<levels) & (alt>=levels)).sum()),
        avoid_hard_cut=int(((actual<levels*.8)&(alt>=levels*.8)).sum()),
        shelf_up=int((shelf>actual).sum()), shelf_down=int((shelf<actual).sum()),
        shelf_target_sum=float(shelf.astype(float).sum()),
        plus_late_raises=int((plus_late>actual).sum()),
        joint_raises=int((joint>actual).sum()),
        reverses_cut=int(((actual<levels) & (alt>levels)).sum()),
        plus_late_by_quintile=[int(ids.sum()) for ids in np.array_split(plus_late>actual,5)],
        joint_by_quintile=[int(ids.sum()) for ids in np.array_split(joint>actual,5)],
        affected_by_quintile=[int(ids.sum()) for ids in np.array_split(affected,5)],
        changing_by_quintile=[int(ids.sum()) for ids in np.array_split(actual!=alt,5)],
        old_target_sum=float(actual.astype(float).sum()),
        shadow_target_sum=float(alt.astype(float).sum()),
        negative_units_time=float(-valued[negative].astype(float).sum()),
        negative_over_person_budget=int(((alternative-wealth)>budget).sum()))


def achieved(c,s,elasticity,metrics,panels=None):
    from scripts.price_households import observed
    rows = observed(c,s,elasticity)
    if panels is not None:
        panels.append(rows)
    living,fixed = rows["mean"],rows["fixed"]
    return dict(pre_threshold=int(rows["pre_threshold"].sum()),
        mean=float(living.mean()),median=float(np.median(living)),
        p10=float(np.quantile(living,.1)),fixed_median=float(np.median(fixed)),
        fixed_mean=float(fixed.mean()),published_mean=metrics["living_standard_mean"],
        published_median=metrics["living_standard_median"],published_p10=metrics["living_standard_p10"],
        published_fixed_median=metrics["fixed_basket_living_standard_median"],
        published_fixed_mean=metrics["fixed_basket_living_standard_mean"])
