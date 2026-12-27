"""Audit production headroom before marketable goods are made, without changing any turn."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint, _atomic_write_json, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live
from scripts.mature_capture import as_trades, check_state
from scripts.observe_price_chains import history
from scripts.price_material_audit import allocation, flows
from scripts.run_price_trials import decision_hashes

F = np.float32
EPS = F(1e-6)
OPENING = ("stock", "stock_limit", "efficiency", "sales_price", "purchase_times", "period_time_debt")
CATEGORIES = ("other_skill", "no_time", "no_room", "low_ask", "lost_priority",
              "limited_space", "limited_time")


def opening_turn(c, pre, s, t):
    """Align peer trades, own shelf use and exchanges before the surplus decision."""
    a,b,x,y = (t[name] for name in ("actor","peer","x","y"))
    _, start = flows(pre["stock"],t)
    target = s.base_need+(s.needs_level[:,None]-F(1.)).clip(min=0)*s.market.previous_elastic_need
    low = s.needs_level < F(c.small_needs_increase)
    target[low] = s.base_need[low]
    taken = np.minimum(start,target)
    before = start-taken
    pending = target-taken.astype(F)
    need = ~t["inventory"]
    # A peer's purchase from an earlier actor arrived before shelf use.
    # An own direct receipt is consumed, not added to shelf stock.
    purchases = pre["purchase_times"].copy()
    old = a < b
    np.add.at(purchases, (b[old],y[old]), 1)
    np.add.at(purchases, (a[need],x[need]), 1)
    np.subtract.at(pending, (a[need],x[need]), t["x_net"][need].astype(F))
    np.maximum(pending,0.,out=pending)
    np.subtract.at(before, (a[need],y[need]), t["y_gross"][need])
    if before.min() < -1.e-7:
        raise ValueError("Negative pre-production stock")
    np.maximum(before,0.,out=before)
    speed = pre["efficiency"]
    budget = F(c.cycle_time_budget)
    own = allocation(pending,s.base_need,target,speed,budget,True)[0]
    np.testing.assert_allclose(pending-own,s.need,rtol=3.e-6,atol=2.e-5)
    required = np.cumsum(pending/speed,axis=1,dtype=F)[:,-1]
    cash = np.maximum(budget-np.where(required>EPS,required,F(0.)),0.)
    cash += np.minimum(pre["period_time_debt"], F(0.))/F(2.)
    sent = np.zeros_like(start)
    np.add.at(sent,(a,y),t["y_gross"])
    np.add.at(sent,(b,x),t["x_gross"])
    return dict(before=before,purchases=purchases,own=own,cash=cash,sent=sent,
                demand=target.sum(axis=0,dtype=float))


def choose(c, pre, talent, base, plan):
    """Replay the greedy ranking independently. After a fill the other scores never change."""
    start = plan["before"]
    speed, ask = pre["efficiency"], pre["sales_price"]
    if (speed<=0.).any() or not np.isfinite(ask).all() or start.shape!=speed.shape:
        raise ValueError("Invalid production inputs")
    room = (pre["stock_limit"].astype(float)-start).astype(F)
    exception = ((plan["purchases"]==0) &
                 (start > (F(c.stock_limit_multiplier)*base[:,0:1]).astype(float)))
    gate = exception | (F(1.)/speed <= F(c.price_hike)*ask)
    score = speed - F(1.)/np.maximum(ask,EPS)
    gifted = talent>0.
    eligible = gifted & (room>1.) & gate & (score>=0.)
    # Rust replaces the winner also on equality: use the last of equal columns.
    ranks = np.argsort(np.where(eligible,score,-np.inf),axis=1,kind="stable")[:,::-1]
    left = plan["cash"].copy()
    exact = np.zeros_like(speed)
    for k in range(speed.shape[1]):
        active = np.flatnonzero(left>=1.)
        select = ranks[active,k]
        valid = eligible[active,select]
        if not valid.any():
            break
        idx = active[valid],select[valid]
        maximum = speed[idx]*left[idx[0]]
        quantity = np.minimum(maximum,room[idx])
        exact[idx] = quantity
        left[idx[0]] = np.where(maximum<room[idx], F(0.),
                                left[idx[0]]-(F(c.switch_time)+quantity/speed[idx]))
    # After the inventory exchange spare time can go to an untrained good;
    # it cannot increase these trained-stock quantities.
    first = np.zeros_like(eligible)
    first[np.arange(len(speed)),ranks[:,0]] = True
    cap = np.where(plan["cash"][:,None]>=1.,speed*plan["cash"][:,None],F(0.))
    shelf = np.where(room>1.,np.minimum(room,cap),F(0.))
    possible = np.where(eligible,shelf,0.)
    if np.any(exact>possible):
        raise ValueError("Actual production exceeded an individual upper bound")
    tag = np.select((~gifted, plan["cash"][:,None]<1., room<=1., ~gate | (score<0.),
                     exact<=0., exact>=room), np.arange(len(CATEGORIES)-1),len(CATEGORIES)-1)
    return dict(exact=exact,room=room,cap=cap,shelf=shelf,possible=possible,tag=tag,
                first=first&eligible,gate=gate,score=score,eligible=eligible,remaining=left)


def verify_made(s,plan,choices,c):
    trained = s.talent_mask>0
    observed = s.produced_this_period
    target = plan["own"]+choices["exact"]
    np.testing.assert_array_equal(target[trained],observed[trained])
    if c.initial_efficiency!=1.:
        raise ValueError("Only unit-speed untrained spare production supported")
    extra = observed[~trained].astype(float)-target[~trained]
    if np.any(extra<0.):
        raise ValueError("Unexplained missing non-gifted production")
    residual = np.where(trained,0.,observed.astype(float)-target).sum(axis=1)
    np.testing.assert_allclose(choices["remaining"].astype(float)-residual,
                               s.time_remaining,atol=2.e-6*c.cycle_time_budget,rtol=1.e-6)


def measure(c,pre,s,t,leaders):
    plan = opening_turn(c,pre,s,t)
    r = choose(c,pre,s.talent_mask,s.base_need,plan)
    verify_made(s,plan,r,c)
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


def collapse(rows):
    results = {}
    for kind in rows[0]:
        obs = {k:np.stack([r[kind][k] for r in rows]) for k in rows[0][kind]}
        series = obs.pop("agent")
        means = {k:v.mean(axis=0,dtype=float) for k,v in obs.items()}
        np.testing.assert_allclose(sum(means["cause_"+k] for k in CATEGORIES),1.)
        valid = obs["talented"]
        np.testing.assert_allclose((obs["stock_time"]+obs["own_time"])[valid],
                                   obs["time_share"][valid],atol=1.e-6)
        for small,large in (("actual","eligible"),("eligible","shelf"),("shelf","free"),("free","")):
            actual = obs[small+"_capacity"]
            bound = obs[large+"_capacity" if large else "capacity"]
            if np.any(actual>bound*(1.+1.e-6)+1.e-10):
                raise ValueError(f"{small} capacity exceeds preceding bound")
        for j,ids in enumerate(series.T):
            if kind!="actual" and ids.min()!=ids.max():
                raise ValueError("Selection used later observations")
            if not (means["stock_time"][j] <= means["bid_time"][j]+1.e-6 and
                    means["time_share"][j]<=1.+2.e-6):
                raise ValueError("Invalid production time")
        results[kind] = [dict(good=k,first_agent=int(el[0]),agents=int(len(np.unique(el))),
                most_frequent=float(np.bincount(el).max()/len(el)),
                **{name:float(v[k]) for name,v in means.items()}) for k,el in enumerate(series.T)]
    return results


def assess(folder, start, end, size):
    point = folder/f"state_{start}"
    e = load_checkpoint(point)
    c = e.config
    if not (c.population in (3000,10000) and c.active_acquaintances==c.acquaintances==100
            and c.goods==30 and e.cycle==start and 1<=size<=end-start
            and c.basic_round_elastic and not c.legacy_extra_demand_round
            and c.experimental_consumption_rule=="baseline" and e.state.stock.dtype==np.float64):
        raise ValueError(f"Unexpected checkpoint {folder}")
    ref = history(folder,start+1,end)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    reports = []
    audit = {k:digest(Path(__file__).with_name(k)) for k in (
        'price_material_audit.py','observe_price_chains.py','run_price_trials.py')}
    count = 0
    trajectory = hashlib.sha256()
    while e.cycle<end:
        s = e.state
        if e.cycle==end-size:
            leaders = dict(earlier=s.recent_production.argmax(axis=0),
                           fastest=s.efficiency.argmax(axis=0))
        if e.cycle>=end-size:
            pre = {k:getattr(s,k).copy() for k in OPENING}
        payload = _metrics_payload(e.step(),e)
        t = as_trades(e)
        metrics, decisions = ref[e.cycle]
        hashes = decision_hashes(e,t)
        del e._price_attempts
        if not (payload==metrics and all(decisions[k]==v for k,v in hashes.items()) and
                len(t)==payload["accepted_trade_count"] and check_live(e) and
                e._native_basket_execution["rayon_workers"]==8):
            raise ValueError(f"Different serial history on {e.cycle}")
        trajectory.update(json.dumps([metrics,hashes],sort_keys=True,allow_nan=False).encode())
        if e.cycle>end-size:
            try:
                reports.append(measure(c,pre,e.state,t,leaders))
            except (ValueError, AssertionError) as err:
                raise ValueError(f"{folder} cycle {e.cycle}") from err
            count += len(t)
    stop = folder/f"state_{end}"
    if not stop.is_dir():
        stop=folder
    check_state(e,stop)
    return dict(results=collapse(reports),start=start,first=end-size+1,cycle=end,trades=count,
                checkpoint=digest(point/"checkpoint_latest.npz"),decisions=trajectory.hexdigest(),
                verified=digest(stop/"checkpoint_latest.npz"),native=digest(native_binary_path()),
                population=c.population,goods=c.goods,contacts=c.active_acquaintances,audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folders", nargs="+", type=Path, required=True)
    parser.add_argument("--start",type=int,required=True)
    parser.add_argument("--end",type=int,required=True)
    parser.add_argument("--size",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    _worker_setup(8)
    with AwakeGuard():
        for d in args.folders:
            v = assess(d,args.start,args.end,args.size)
            v.update(folder=d.as_posix(),script=digest(Path(__file__)))
            target = args.out/f"{v['population']}_{d.name}_{v['first']}_{args.end}.json"
            if target.is_file() and json.loads(target.read_bytes())!=v:
                raise ValueError(f"Existing measurements differ in {target}")
            _atomic_write_json(target,v)
            print(target,v["trades"],"verified",flush=True)


if __name__=="__main__":
    main()
