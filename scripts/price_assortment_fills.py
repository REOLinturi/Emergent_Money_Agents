"""Audit f32 batch sizes against f64 shelves, retaining the signed narrow observer.

A rounded first fill can leave a profitable gap greater than one unit. Replay
only rows that could hit it; the test uses planned quantities, not the outcome.
"""
import numpy as np

from scripts.price_supplier_focus import F, CATEGORIES, opening_turn, choose, verify_made


def audit_fills(c, pre, plan, r, cycle):
    limit, speed = pre["stock_limit"], pre["efficiency"]
    exact, start = r["exact"], plan["before"]
    # Below 2**24, float32 production limits are spaced by at most one unit.
    i, g = np.nonzero((exact >= 2**24) & (exact == r["room"]))
    residue = (limit[i,g].astype(float) - (start[i,g] + exact[i,g])).astype(F)
    rows = np.unique(i[residue > F(1.)])
    logs = []
    increments = {}
    switch = F(c.switch_time)
    for a in rows:
        stock = start[a].copy()
        budget = F(plan["cash"][a])
        total = plan["own"][a].copy()
        batches = np.zeros_like(exact[a])
        rank = np.flatnonzero(r["eligible"][a])
        rank = rank[np.argsort(r["score"][a,rank],kind="stable")[::-1]]
        # Prices and scores are frozen during surplus production. A change to
        # stock can only affect the already eligible good just manufactured.
        repeats = []
        for j in rank:
            room = F(float(limit[a,j])-stock[j])
            while room > F(1.) and budget >= F(1.):
                cap = F(speed[a,j]*budget)
                qty = min(room,cap)
                if qty <= 0. or stock[j]+qty <= stock[j]:
                    raise ValueError("Non-progressing production replay")
                if batches[j] > 0.:
                    repeats.append(dict(good=int(j),first=float(batches[j]),space=float(room),
                                        refill=float(qty),time=float(qty/speed[a,j]),
                                        setup=float(switch) if cap>=room else 0.))
                stock[j] += qty
                batches[j] += qty
                total[j] += qty
                budget = F(0.) if cap<room else budget-(switch + qty/speed[a,j])
                room = F(float(limit[a,j])-stock[j])
            if budget < F(1.):
                break
        if not repeats:
            np.testing.assert_array_equal(batches,exact[a])
            np.testing.assert_equal(budget,r["remaining"][a])
            continue
        changed = np.flatnonzero(total != (plan["own"][a]+exact[a]))
        logs.append(dict(cycle=cycle,actor=int(a),batches=repeats,
                         remaining_delta=float(budget)-float(r["remaining"][a]),
                         other=[dict(good=int(j),before=float(exact[a,j]),after=float(batches[j]))
                                for j in changed if all(j!=x["good"] for x in repeats)]))
        exact[a] = batches
        r["remaining"][a] = budget
        r["tag"][a,rank] = np.where(batches[rank]<=0.,CATEGORIES.index("lost_priority"),
                                    np.where(batches[rank]>=r["room"][a,rank],
                                             CATEGORIES.index("limited_space"),
                                             CATEGORIES.index("limited_time")))
        if np.any(total != plan["own"][a]+batches):
            increments[int(a)] = total
    return logs,increments


def summarize(logs,turns):
    extra = [b for item in logs for b in item["batches"]]
    return dict(turns=turns,affected=len(logs),people=len({r["actor"] for r in logs}),
                repeats=len(extra),setup=sum(b["setup"] for b in extra),
                refill_time=sum(b["time"] for b in extra),
                other_changed=sum(bool(r["other"]) for r in logs),
                lost_units=sum(d["before"]-d["after"] for r in logs for d in r["other"]),
                max_gap=max((b["space"] for b in extra),default=0.),records=logs)


def measure(c,pre,s,t,leaders,cycle,logs):
    plan = opening_turn(c,pre,s,t)
    r = choose(c,pre,s.talent_mask,s.base_need,plan)
    extra,partial = audit_fills(c,pre,plan,r,cycle)
    logs.extend(extra)
    if partial:
        # Keep the original result check when f32 additions are non-associative.
        # These rows use the independently accumulated chronological totals.
        own, made = plan["own"].copy(),r["exact"].copy()
        for a,row in partial.items():
            own[a] = 0.
            made[a] = row
        verify_made(s,dict(plan,own=own),dict(r,exact=made),c)
    else:
        verify_made(s,plan,r,c)
    return leader_bounds(c,pre,s,leaders,plan,r)


def leader_bounds(c,pre,s,leaders,plan,r):
    """Same units, order and definitions as the original signed 30-good control."""
    produced = s.produced_this_period
    best = produced.argmax(axis=0)
    market = produced.sum(axis=0,dtype=float)
    demand = plan["demand"]
    if np.any(market<=0.) or np.any(demand<=0.):
        raise ValueError("Missing a product")
    result = {}
    for kind,agent in {**leaders, "actual":best}.items():
        g = np.arange(c.goods)
        index = (agent,g)
        speed = pre["efficiency"][index].astype(float)
        capacity = speed*c.cycle_time_budget
        tags = r["tag"][index]
        gifted = s.talent_mask[index]>0
        # Three successive one-turn upper bounds, all before the inventory trade.
        cap,space,bid,made = (r[key][index].astype(float) for key in ("cap","shelf","possible","exact"))
        possible = np.where(gifted,bid,0.)
        room_and_time = (cap>0.) & (r['room'][index]>1.) & gifted
        price_ratio = pre['sales_price'][index].astype(float)*speed
        left = plan["cash"][agent].astype(float)
        observed = produced[index].astype(float)
        room = np.maximum(0.,r["room"][index].astype(float))
        initial = pre["stock_limit"][index].astype(float)
        values = dict(agent=agent,actual_lead=(agent==best),talented=gifted,first=r["first"][index],
                      time_share=observed/capacity,stock_time=made/capacity,
                      own_time=plan["own"][index]/capacity,
                      other_direct_time=(plan["own"][agent].astype(float)/pre["efficiency"][agent]).sum(axis=1)
                                         /c.cycle_time_budget-plan["own"][index]/capacity,
                      remaining=left/c.cycle_time_budget,market_share=observed/market,
                      capacity=capacity/demand,free_capacity=cap/demand,shelf_capacity=space/demand,
                      eligible_capacity=possible/demand,actual_capacity=made/demand,
                      free_time=cap/capacity,space_time=space/capacity,bid_time=possible/capacity,
                      outgoing=plan["sent"][index]/demand,pre_stock=plan["before"][index]/demand,
                      limit=initial/demand,empty_room=room/demand,
                      no_time=left<1.,no_space=room<=1.,below_cost=r["score"][index]<0.,
                      gate_fail=~r["gate"][index],
                      weak_index=r["gate"][index]&(r["score"][index]<0.),
                      score_alone=room_and_time&r["gate"][index]&(r["score"][index]<0.),
                      rejected_with_time=(tags==CATEGORIES.index("low_ask"))&(r["remaining"][agent]>=1.),
                      idle_after_surplus=np.maximum(0.,r["remaining"][agent])/float(c.cycle_time_budget),
                      ask_cost_ratio=price_ratio,
                      eligible=r["eligible"][index]&(left>=1.),
                      excess_output=made>plan["sent"][index],
                      full_stock=plan["before"][index]>=initial,
                      demand_per_head=demand/c.population,
                      speed=speed,
                      full_time=observed/capacity>=.9,gt_half=observed/capacity>=.5)
        for k,name in enumerate(CATEGORIES):
            values["cause_"+name] = tags==k
        result[kind] = values
    return result
