"""Private, forward-looking signals vs replayed total consumption baskets."""
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.basket_order_capture import DEST, MODES, screen, unpack
from scripts.equal_capture import OUT, SEEDS, TRACE
from scripts.mature_capture import FIRST, LAST
from scripts.necessity_forecast import SOURCE
from scripts.reserve_capture import DEST as RESERVE, gate

OUTPUT = Path("experiment_results/basket_order.json")
TOL = .01


def prices(x, g):
    return np.take_along_axis(x, g.astype(int), axis=1)


def rule(pivot, bid, ask, available, floor, active):
    """Three live offers: planned, urgent and substitute. No later trades."""
    x, y = pivot[:,:,1:3].astype(int).transpose(2,0,1)
    q, pay = pivot[:,:,3], pivot[:,:,4]
    cost = prices(ask,y)*pay
    net = q*prices(bid,x)-cost
    same = q[:,2] >= q[:,0]
    premium = cost[:,2]*q[:,0]/np.maximum(q[:,2], 1.e-12)-cost[:,0]
    remaining = available-pay[:,0]
    # Estimate the remaining urgent offer at the current exchange rate.
    rate = pay[:,1]/np.maximum(q[:,1], 1.e-12)
    after = ((remaining-floor)/np.maximum(rate,1.e-12)-1/3).astype(np.float32).astype(float)
    after = np.where((remaining > gate(floor)) & (after >= .5), np.minimum(q[:,1],after), 0.)
    risk = net[:,1]*(1-after/np.maximum(q[:,1], 1.e-12))
    valid = active & same & (risk > np.maximum(0.,premium))
    return dict(signal=valid, expensive=valid & (premium > 0),
                independent=(pivot[:,0,0] != pivot[:,1,0]) & (pivot[:,1,0] != pivot[:,2,0]),
                exhausted=active & (remaining <= gate(floor)), same=same & active,
                alternative_better=active & (net[:,2] > net[:,0]),
                premium=premium, risk=risk, amount=q[:,0], alt_amount=q[:,2])


def observable(p, bid, ask, eff, aux):
    """Local gross payments, net receipts and their own-time equivalents."""
    x,y = p[:,:,1:3].astype(int).transpose(2,0,1)
    received,paid = p[:,:,3], p[:,:,4]
    value = received*prices(bid,x)
    cost = paid*prices(ask,y)
    hours = received/prices(eff,x).clip(min=1.e-6)
    make = paid/prices(eff,y).clip(min=1.e-6)
    def signed(a):
        return np.sign(a)*np.log1p(abs(a))
    return np.column_stack((np.ones(len(p)), np.log1p(value), np.log1p(cost),
                            signed(value-cost), signed(hours-make), signed(aux["premium"]),
                            signed(aux["risk"]), aux["same"], aux["exhausted"],
                            aux["independent"], p[:,0,0]==p[:,2,0],
                            signed(value[:,2]-cost[:,2]-value[:,0]+cost[:,0])))


def two_quotes(first, second, bid, ask, eff):
    """Conditional on local counterparties quoting the second leg again."""
    outputs = []
    for buy,sell in ((bid,ask), (1/eff,1/eff)):
        scores = np.zeros(first.shape[:2])
        for rows in (first,second):
            scores += rows[:,:,3]*prices(buy,rows[:,:,1])-rows[:,:,4]*prices(sell,rows[:,:,2])
        outputs.append(scores-scores[:,0:1])
    return outputs


def measure(data, meta, real, seed, n, warned):
    h,w,p = data["header"], data["wallet"], data["pivot"]
    got,pay = data["got"], data["pay"]
    actors = h[:,0,0].astype(int)
    # Private bid is for net units received. Ask charges full gross debit.
    bid,ask,eff = (w[:,0,:,k] for k in (3,4,5))
    value = (got*bid[:,None]).sum(axis=2)
    outlay = (pay*ask[:,None]).sum(axis=2)
    surplus = value-outlay
    time_stock = (pay/np.maximum(eff[:,None],1.e-6)).sum(axis=2)
    need_time = h[:,:,9]
    budget = h[:,:,8].clip(min=0.)
    # Residual requirements are before own production. Reserve time balance
    # for the same bundle, charging forgone goods at own replacement cost.
    time_net = -need_time-time_stock
    short = need_time.astype('f') > budget.astype('f')+np.float32(1.e-6)
    unfilled = np.maximum(need_time-budget,0.)
    active = h[:,:,2] >= 0
    ix = np.searchsorted(real["actor"], actors) + h[:,2,2].clip(min=0).astype(int)
    at = np.flatnonzero(active[:,2])
    if len(at):
        current = real[ix[at]]
        np.testing.assert_array_equal(current["actor"], actors[at])
        np.testing.assert_array_equal(current["inventory"], False)
        np.testing.assert_array_equal(current["x_net"], p[at,0,3])
        np.testing.assert_array_equal(current["y_gross"], p[at,0,4])
        np.testing.assert_array_equal(p[at,1,1], h[at,2,5])
        np.testing.assert_array_equal(p[at,1,2], h[at,2,4])
        np.testing.assert_array_equal(p[at,2,1], h[at,2,3])
        assert np.all(p[at,2,2] != h[at,2,4])
    available, floor = np.zeros(len(actors)), np.zeros(len(actors))
    available[at], floor[at] = meta[ix[at],1], meta[ix[at],3]
    aux = rule(p, bid, ask, available, floor, active[:,2])
    aux["observable"] = observable(p,bid,ask,eff,aux)
    aux["two"],aux["two_time"] = two_quotes(p,data["second"],bid,ask,eff)
    effective = np.maximum(need_time,1.e-12)
    ratio = (1-budget/effective).clip(0,1)
    residual = w[:,:,:,1]
    unmet = ratio*(residual*bid[:,None]).sum(axis=2)
    # Cost of adverse revaluation of all changed balances (+/- 10%).
    changes = (abs(got-got[:,0:1])*bid[:,None] +
               abs(pay-pay[:,0:1])*ask[:,None]).sum(axis=2)
    net = surplus-surplus[:,0:1]
    seats = np.arange(len(actors))
    original = h[:,2,3].astype(int)
    urgent = h[:,2,5].astype(int)
    paid = h[:,2,4].astype(int)
    def delta(arr, index):
        x = arr[seats,:,index]
        return x-x[:,0:1]
    return dict(a=actors, seed=np.full(len(actors),seed), cycle=np.full(len(actors),n),
                active=active, protected=h[:,:,4].astype(int), x=original, u=urgent, y=paid,
                original_delta=delta(got, original), urgent_delta=delta(got, urgent),
                saved= -delta(pay, paid), material=changes, net=net, baseline=surplus[:,0],
                own=need_time[:,0:1]-need_time, time=time_net-time_net[:,0:1],
                spare=(budget-need_time).clip(min=0.)-(budget[:,0:1]-need_time[:,0:1]).clip(min=0.),
                risk_hours=unfilled[:,0:1]-unfilled, short=short, unmet=unmet[:,0:1]-unmet,
                trades=h[:,:,7]-h[:,0:1,7], check=np.isin(actors, warned["actors"]),
                pivot_match=np.isin(ix, warned["indices"]) & active[:,2],
                got=value-value[:,0:1], cost=outlay-outlay[:,0:1], pivot=p, **aux)


def collect(seed):
    name = f"{seed}_inventory_bid"
    dest = DEST/name
    stats = json.loads((dest/"verified.json").read_text())
    path = RESERVE/f"panel_{seed}.npz"
    with np.load(path) as old:
        mask = old["warn"] & old["replace"] & (old["premium"] > 0)
        past = {k:old[k][mask] for k in ("cycle","a","i","win0","combined_win")}
    out = []
    examples = []
    for n in range(FIRST,LAST+1):
        raw = dest/f"baskets_{n}.npz"
        if digest(raw) != stats["days"][str(n)]["sha256"]:
            raise ValueError("Unverified panel")
        with np.load(TRACE/name/f"trade_{n}.npz") as f, np.load(raw) as z, np.load(
                OUT/name/f"pre_{n}.npz") as b, np.load(OUT/name/f"q_{n}.npz") as q:
            actors,_ = screen(b["rows"])
            day = past["cycle"] == n
            warned = dict(actors=past["a"][day], indices=past["i"][day])
            data = unpack(z["raw"],actors,f["trades"])
            result = measure(data,q["meta"],f["trades"],seed,n,warned)
            real = f["trades"]
            t = real[~real["inventory"]]
            with np.load(SOURCE/name/f"position_{n}.npz") as state:
                bid, ask = state["bid"], state["ask"]
            np.testing.assert_array_equal(bid[actors],data["wallet"][:,0,:,3])
            np.testing.assert_array_equal(ask[actors],data["wallet"][:,0,:,4])
            gross = t["x_net"]*bid[t["actor"],t["x"]] - t["y_gross"]*ask[t["actor"],t["y"]]
            np.testing.assert_allclose(np.bincount(t["actor"],weights=gross,minlength=len(bid))[actors],
                                       result["baseline"],atol=1.e-7)
            stats["days"][str(n)]["all_surplus"] = float(gross.sum())
            for path_seed, day_n, actor in ((2039,418,1094),(2053,421,916)):
                if (path_seed,day_n) == (seed,n):
                    j = int(np.flatnonzero(actors == actor)[0])
                    examples.append(dict(actor=actor, cycle=n, seed=seed,
                        **{k:result[k][j].tolist() for k in ("pivot","net","time","own","premium",
                                                              "risk","signal","urgent_delta","original_delta")},
                        got=data["got"][j].tolist(), pay=data["pay"][j].tolist()))
            oldwin = day & (past["win0"] | past["combined_win"])
            result["prior_win"] = np.isin(actors,past["a"][oldwin])
            out.append(result)
    panel = join(out)
    stats["examples"] = examples
    np.savez(DEST/f"measured_{seed}.npz",**panel)
    return stats, panel


def join(ds):
    return {k:np.concatenate([d[k] for d in ds]) for k in ds[0]}


def stats(d, which, mask):
    ix = np.flatnonzero(mask)
    mode = np.broadcast_to(which, mask.shape)[ix]
    def get(k):
        return d[k][ix,mode]
    gain, time, work, loss = (get(k) for k in ("net", "time", "own", "unmet"))
    short = d["short"][ix,0]
    def count(m):
        return int(np.count_nonzero(m))
    win = gain > TOL
    result = dict(n=len(ix), actors=len(np.unique(d["seed"][ix]*10000+d["a"][ix])),
                  wins=count(win), losses=count(gain < -TOL), changed=count(get("material") > TOL),
                  time_up=count(time > TOL), time_down=count(time < -TOL),
                  work_less=count(work > TOL), work_more=count(work < -TOL),
                  together=count(win & (time > TOL)), robust=count(gain-.1*get("material") > TOL),
                  robust_loss=count(gain+.1*get("material") < -TOL),
                  fill_up=count(loss > TOL), fill_down=count(loss < -TOL),
                  short=count(short), fixed=count(short & ~get("short")), broke=count(~short & get("short")),
                  baseline=float(d["baseline"][ix].sum()))
    for k in ("net","got","cost","own","time","spare","risk_hours","unmet","trades"):
        result[k] = float(get(k).sum())
    if len(ix):
        result["median"] = float(np.median(gain))
        result["trim"] = float(np.clip(gain,*np.quantile(gain,[.01,.99])).sum())
        result["max"] = float(gain.max())
        result["min"] = float(gain.min())
        result["win_total"] = float(gain[win].sum())
        result["loss_total"] = float(gain[gain < -TOL].sum())
    if np.all((mode == 2) | (mode == 3)):
        u,x = get("urgent_delta"),get("original_delta")
        result.update(urgent_up=count(u > .001), urgent_down=count(u < -.001),
                      original_down=count(x < -.001), both=count((u>.001)&(x>=-.001)),
                      both_net=count((u>.001)&(x>=-.001)&win),
                      pay_less=count(get("saved") > .001))
    return result


def summarize(d):
    active = d["active"]
    all_rows = np.ones(len(active),bool)
    tight = active[:,2]
    # The envelope uses whole replanned outcomes, never the rule inputs.
    best = np.argmax(d["net"],axis=1)
    safe = np.argmax(np.where((d["time"]>=-TOL)&(d["unmet"]>=-TOL)
                              & ~(d["short"] & ~d["short"][:,0:1]), d["net"], -np.inf),axis=1)
    out = dict(all=stats(d,0,all_rows), envelope=stats(d,best,all_rows), safe=stats(d,safe,all_rows))
    # Compare both interventions on the same initial quote, not just against the control.
    paired = (d["net"][:,3]-d["net"][:,2])[d["signal"]]
    out["paired"] = dict(n=len(paired), switch=int((paired>TOL).sum()),
                         priority=int((paired < -TOL).sum()), net=float(paired.sum()))
    for label,valid in (("two", d["two"] > TOL),
                        ("two_agree",(d["two"] > TOL)&(d["two_time"] > TOL))):
        rank = np.argmax(np.where(valid,d["two"],0.),axis=1)
        mode = np.where(rank==0,0,rank+1)
        use = mode>0
        out[label] = {k:stats(d,mode,m) for k,m in dict(all=use, rare=use & (d["y"]<8),
            other=use & (d["y"]>=8), priority=mode==2, switch=mode==3,
            late=use & (d["cycle"]>=419), previous=use & d["check"]).items()}
    for j in (1,2,3):
        base = active[:,j]
        rare = d["protected"][:,j] < 8
        groups = dict(all=base, rare=base & rare, other=base & ~rare,
                      earlier_warning=d["check"], earlier_hit=d["prior_win"])
        if j != 1:
            for field in ("signal","expensive","exhausted","same","alternative_better","pivot_match"):
                groups[field] = base & d[field]
            groups.update(no_signal=tight & ~d["signal"], signal_rare=d["signal"] & rare,
                          same_offer_premium=d["expensive"] & (abs(d["alt_amount"]-d["amount"])<.001)
                              & (d["pivot"][:,0,0]==d["pivot"][:,2,0]),
                          signal_more=d["signal"] & (d["urgent_delta"][:,j]>.001),
                          signal_not_more=d["signal"] & (d["urgent_delta"][:,j]<=.001),
                          signal_same_buy=d["signal"] & (d["pivot"][:,0,0]==d["pivot"][:,2,0]),
                          g0=base & (d["y"] == 0),
                          signal_g0=d["signal"] & (d["y"] == 0),
                          signal_independent=d["signal"] & d["independent"],
                          signal_equal=d["signal"] & (abs(d["alt_amount"]-d["amount"])<.001),
                          signal_large=d["signal"] & (d["alt_amount"]>1.5*d["amount"]),
                          previous_pivot=d["pivot_match"] & d["prior_win"],
                          signal_other=d["signal"] & ~rare,
                          signal_after=d["signal"] & (d["cycle"]>=419),
                          signal_exhausted=d["signal"] & d["exhausted"],
                          cheap=d["signal"] & ~d["expensive"],
                          exhaust_rare=d["exhausted"] & rare, exhaust_other=d["exhausted"] & ~rare)
        else:
            groups["loose"] = base & ~tight
        out[MODES[j]] = {k:stats(d,j,m) for k,m in groups.items()}
    return out


def forecast(d):
    # Separate economic paths and disjoint time windows. Training targets
    # are changes in basket value, not product labels or decision counts.
    result = {}
    eligible = d["active"][:,2]
    for seed in SEEDS:
        learn = eligible & (d["cycle"]<=414) & (d["seed"]!=seed)
        test = eligible & (d["cycle"]>=419) & (d["seed"]==seed)
        x = d["observable"]
        center = x[learn].mean(axis=0)
        center[0] = 0.
        z = (x-center)/x[learn].std(axis=0).clip(min=.1)
        z[:,0] = 1.
        y = d["net"][learn,2:4]
        # Downweight extreme gains/losses. The choice never uses realized
        # replan results at test time.
        response = np.sign(y)*np.log1p(abs(y))
        penalty = 10.*np.eye(z.shape[1])
        penalty[0,0] = 0.
        coef = np.linalg.solve(z[learn].T@z[learn]+penalty, z[learn].T@response)
        predicted = z@coef
        choose = np.where(predicted.max(axis=1)>0., 2+np.argmax(predicted,axis=1),0)
        result[seed] = dict(train=int(learn.sum()), test=int(test.sum()),
                            priority=int(((choose==2)&test).sum()), switch=int(((choose==3)&test).sum()),
                            selected=stats(d,choose,test & (choose!=0)),
                            rare=stats(d,choose,test & (choose!=0) & (d["y"]<8)),
                            fixed_priority=stats(d,2,test), fixed_switch=stats(d,3,test),
                            signal=stats(d,3,test & d["signal"]))
    return result


def run():
    output = dict(arms={}, tolerance=TOL)
    tables = []
    for seed in SEEDS:
        path = DEST/f"measured_{seed}.npz"
        record, d = collect(seed)
        output["arms"][seed] = dict(source=record, panel=digest(path), summary=summarize(d))
        tables.append(d)
        print(seed,len(d["cycle"]),flush=True)
    data = join(tables)
    output["pooled"] = summarize(data)
    output["forecast"] = forecast(data)
    output["counts"] = {k:sum(day[k] for arm in output["arms"].values()
                               for day in arm["source"]["days"].values())
                        for k in ("trades","payments","buyers","active","checked","all_surplus")}
    OUTPUT.write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__ == "__main__":
    _worker_setup(8)
    with AwakeGuard():
        run()
