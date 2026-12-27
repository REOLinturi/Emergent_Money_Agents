"""Audit private payment prices offline, without modifying an engine or checkpoint."""
import json
from collections import deque
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.equal_capture import TRACE, OUT, SEEDS
from scripts.necessity_forecast import SOURCE
from scripts.mature_capture import FIRST, LAST

STATES = Path("runs/payment_access_2039_2053")
RESULT = Path("experiment_results/payment_prices.json")
SNAPS = (385, 410)
EPS = 1.e-6
F = np.float32
G = 30


def read(path, keys):
    with np.load(path) as f:
        return {k: f[k] for k in keys.split()}


def load(name, n):
    d = read(SOURCE/name/f"position_{n}.npz", "role ask bid need")
    d.update(read(OUT/name/f"pre_{n}.npz", "floor"))
    d.update(read(OUT/name/f"q_{n}.npz", "opened closed spoilage limit efficiency"))
    d.update(read(TRACE/name/f"trade_{n}.npz", "trades"))
    return d


def checkpoint(name, n):
    path = STATES/name/f"state_{n}"
    assert json.loads((path/"checkpoint_latest.json").read_bytes())["cycle"] == n
    with np.load(path/"checkpoint_latest.npz") as f:
        return {k: f["state__"+k] for k in ("friend_id transparency stock stock_limit role "
                "purchase_price sales_price sold_last_period purchased_last_period sales_times "
                "sum_period_sales_value").split()}


def flows(d, nxt):
    """Split at each agent's own update. Passive trades after it carry over."""
    t = d["trades"]
    a, b, x, y = (t[k] for k in ("actor", "peer", "x", "y"))
    late = b < a
    assert (a != b).all() and (np.diff(a) >= 0).all()
    bid = d["bid"][a,x]
    own = np.where(t["inventory"], np.minimum(bid,d["ask"][a,x]), bid)
    peer = np.where(late, nxt["bid"][b,y], d["bid"][b,y])
    sell = d["ask"][a,y]
    other = np.where(late, nxt["ask"][b,x], d["ask"][b,x])
    rate = (t["y_net"]/t["x_net"]).astype(F)
    tx = (t["x_net"]/t["x_gross"]).astype(F)
    ca = np.sqrt(own/np.maximum(EPS,sell*(t["y_gross"]/t["x_net"]).astype(F)))
    cb = np.sqrt((peer*rate)/np.maximum(EPS, other/tx))
    ok = (ca > 1.) & (cb > 1.)
    # Interleave the two parties, preserving f32 accumulation order.
    def pair(one, two):
        return np.column_stack((one,two)).ravel()
    owner = pair(a,b)
    sold = pair(y,x)
    bought = pair(x,y)
    sale = pair(t["y_net"],t["x_gross"]).astype(F)
    purchase = pair(t["x_net"],t["y_net"]).astype(F)
    value = pair(np.where(ok,sell*ca,0.),np.where(ok,other*cb,0.))
    after = pair(np.zeros_like(late),late)
    def part(mask):
        result = {}
        for k, goods, v in (("sold",sold,sale),("bought",bought,purchase),
                             ("count",sold,np.ones(len(owner),np.int32)),("value",sold,value)):
            arr = np.zeros_like(d["ask"],dtype=v.dtype)
            np.add.at(arr,(owner[mask],goods[mask]),v[mask])
            result[k] = arr
        top = np.zeros_like(d["ask"])
        np.maximum.at(top,(owner[mask],sold[mask]),value[mask])
        result["top"] = top
        return result
    return part(~after),part(after)


def sold_through(sold, bought):
    return (sold > 0) & (sold.astype(float)+.5 >= bought)


def prices(d, nxt, prev, cur):
    """Separate the defined use-value floor from a new retailer repricing."""
    role = nxt["role"] == 11
    stock = d["closed"] + d["spoilage"].astype(float)
    capacity = np.maximum(d["floor"].astype(float)*4,d["limit"])/(1.-float(F(.1)))**4
    floor = np.minimum(1.,capacity/np.maximum(stock,EPS))/nxt["efficiency"].astype(float)/.95
    base = np.maximum(d["ask"],floor.astype(F))
    ask = nxt["ask"]
    times = prev["count"] + cur["count"]
    full = sold_through(prev["sold"]+cur["sold"],prev["bought"]+cur["bought"])
    partial = sold_through(cur["sold"],cur["bought"])
    eligible = role & (stock <= d["floor"]) & (times > 1)
    blend = eligible & partial
    inc = role & (ask > d["ask"]*1.00001)
    learned = inc & (ask > base*1.00001)
    if np.any(learned & ~blend):
        raise AssertionError("Unexpected retailer price increase")
    predicted = np.minimum(1.3*base.astype(float),
                           (prev["value"]+cur["value"]+base)/(times+1).astype(F))
    np.testing.assert_allclose(ask[blend], np.maximum(predicted,floor)[blend],rtol=3.e-6)
    # Replace just the highest valuation with a neutral observation, preserving
    # the number of sales, physical balances and the sell-through decision.
    neutral = np.minimum(base*1.3, (prev["value"]+cur["value"]+base
                        -np.maximum(prev["top"],cur["top"])+d["ask"])/(times+1))
    depends = learned & (neutral <= base*1.00001)
    dominant = learned & (neutral < (ask+base)*.5)
    return dict(retailer=role, increased=inc, learned=learned, blend=blend,
                floor_only=inc & ~learned, base=base, floor=floor.astype(F),
                dominant=dominant, depends=depends, dominates_two=dominant & (times==2),
                dominates_big=dominant & (ask>=1.2*base),
                role_new=inc & ~learned & (d["role"]!=11),
                less_efficient=inc & ~learned & (nxt["efficiency"] < d["efficiency"]),
                full_cost=inc & ~learned & (stock<=capacity),
                at_floor=role & np.isclose(ask,floor,rtol=2.e-6,atol=0.),
                two=learned & (times==2), big=learned & (ask>=1.2*base),
                cap=learned & (ask>=1.29999*base), mismatch=learned & ~full,
                missed=eligible & full & ~partial)


def personal_interval(prev,cur):
    return {k:prev[k]+cur[k] for k in ("sold","bought","value","count")}


def period_quote(flows, base):
    """Keep the original one-observation prior and cap in each period."""
    return np.minimum(1.3*base,(base+flows["value"])/(1+flows["count"]))


def window_quotes(history, flags, nxt):
    """Vary the upward sales adjustment only. Never feed an alternative forward."""
    now = history[-1]
    base = flags["base"].astype(float)
    ask = nxt["ask"]
    allowed = flags["blend"] | flags["missed"]
    through = sold_through(now["sold"],now["bought"])
    # Keep any actual mark-down; never lower a quote below the current bid.
    anchor = np.maximum(np.minimum(ask,base),nxt["bid"])
    alternatives = {"recorded":ask}
    for width in (1,2,4):
        days = list(history)[-width:]
        count = sum(d["count"] for d in days)
        total = sum(d["value"].astype(float) for d in days)
        mean = (base+total)/(1+count)
        rise = np.minimum(1.3*base,mean)
        updated = np.where(allowed & through,np.maximum(anchor,rise),anchor)
        alternatives[f"w{width}"] = np.where(allowed,updated,ask).astype(F)
        if width > 1:
            # Compare period means with one anchor per interval, keeping
            # the cap, current inventory test and full-period gate fixed.
            avg = sum(period_quote(d,base) for d in days)/width
            raised = np.where(allowed & through, np.maximum(anchor,avg),anchor)
            alternatives[f"period{width}"] = np.where(allowed,raised,ask).astype(F)
        if width == 4:
            repeated = sum((d["count"]>0).astype(int) for d in days) >= 2
            alternatives["confirmed"] = np.where(allowed & ~repeated,anchor,
                                                  alternatives["w4"]).astype(F)
    return alternatives


def window_stats(quotes,flags):
    base = flags["base"]
    result = {}
    for key,price in quotes.items():
        up = flags["retailer"] & (price > base*1.00001)
        result[key] = groups(dict(up=up, big=up & (price>=1.2*base),
            cap=up & (price>=1.29999*base), new=up & ~flags["learned"],
            suppressed=~up & flags["learned"]))
    return result


def count(m):
    return int(np.count_nonzero(m))


def groups(metrics):
    idx = np.arange(G)
    return {k: {key: count(v[:,sel]) for key,v in metrics.items()} for k,sel in (
        ("all",idx>=0),("rare",idx<8),("other",idx>=8),("g0",idx==0))}


def summarize(nxt, flags):
    held = nxt["opened"] > nxt["floor"] + F(1.)
    metrics = {k:v for k,v in flags.items() if v.dtype == bool}
    trade = nxt["trades"]
    for typ, mask in (("paid",~trade["inventory"]),("stock_paid",trade["inventory"])):
        used = np.zeros_like(held)
        used[trade["actor"][mask],trade["y"][mask]] = True
        metrics[typ] = used
        for k in ("retailer","learned","increased","at_floor"):
            metrics[typ+"_"+k] = used & flags[k]
    for k in ("retailer","learned","increased","at_floor","big","mismatch","dominant"):
        metrics["held_"+k] = held & flags[k]
    return groups(metrics)


def combine(items):
    items = list(items)
    if isinstance(items[0],dict):
        return {k:combine(v[k] for v in items) for k in items[0]}
    return sum(items)


def exchanges(d,nxt):
    """Use the peer's post-turn prices only if it has already acted."""
    t = d["trades"]
    a,b,x,y = (t[k] for k in ("actor","peer","x","y"))
    tender = d["ask"][a,y]
    receives = np.where(b<a,nxt["bid"][b,y],d["bid"][b,y])
    my_bid = np.where(t["inventory"],np.minimum(d["bid"][a,x],d["ask"][a,x]),d["bid"][a,x])
    request = np.where(b<a,nxt["ask"][b,x],d["ask"][b,x])
    tx,ty = t["x_net"]/t["x_gross"],t["y_net"]/t["y_gross"]
    lower = request/np.maximum(receives*tx,EPS)
    upper = my_bid*ty/np.maximum(tender.astype(float),EPS)
    np.testing.assert_allclose((lower+upper)/2,t["y_net"]/t["x_net"],rtol=1.e-7)
    result = {}
    for label,kind in (("consume",~t["inventory"]),("inventory",t["inventory"])):
        result[label] = {}
        for key,sel in (("all",y>=0),("rare",y<8),("other",y>=8),("g0",y==0)):
            m = kind & sel
            result[label][key] = dict(n=count(m),lower=count(m & (receives<tender)),
                equal=count(m & (receives==tender)), higher=count(m & (receives>tender)),
                fragile=count(m & (upper<=lower*1.05)),
                fragile20=count(m & (upper<=lower*1.20)),
                via_x=count(m & (my_bid*tx*ty>request)))
    return result


def run(seed, stop=LAST):
    name = f"{seed}_inventory_bid"
    d = load(name,FIRST)
    nxt = load(name,FIRST+1)
    _,prev = flows(d,nxt)
    snapshots,days = {},{}
    windows = []
    history = deque(maxlen=4)
    deals = [exchanges(d,nxt)]
    for n in range(FIRST+1,stop+1):
        d,nxt = nxt,load(name,n+1)
        cur,after = flows(d,nxt)
        deals.append(exchanges(d,nxt))
        flags = prices(d,nxt,prev,cur)
        history.append(personal_interval(prev,cur))
        if len(history)==4:
            quotes = window_quotes(history,flags,nxt)
            windows.append(window_stats(quotes,flags))
        days[n] = summarize(nxt,flags)
        if n in SNAPS:
            state = checkpoint(name,n)
            for k,observed in (("sales_price",nxt["ask"]),("purchase_price",nxt["bid"]),
                               ("sold_last_period",cur["sold"]),("purchased_last_period",cur["bought"]),
                               ("sales_times",after["count"]),("stock_limit",d["limit"])):
                np.testing.assert_array_equal(state[k],observed,err_msg=k)
            np.testing.assert_allclose(state["sum_period_sales_value"],after["value"],rtol=2.e-6)
            snapshots[n] = snapshot(state,nxt,flags,d["ask"],quotes)
        prev = after
    return dict(updates=combine(days.values()), trades=combine(deals), days=days,
                windows=combine(windows) if windows else {}, snapshots=snapshots)


def viable(ask, bid, peer_ask, peer_bid, tx, ty, available, supply, room, need):
    """Same price and lot gates as quote scan; X ordered, Y tendered."""
    valid = (peer_bid / np.maximum(peer_ask,EPS)*tx >
             ask / np.maximum(bid*ty,EPS))
    rate = (peer_ask.astype(float)/np.maximum(peer_bid.astype(float)*tx,EPS)
            + bid.astype(float)*ty/np.maximum(ask.astype(float),EPS))/2.
    cap = np.minimum(np.minimum(need, supply*tx),
                     np.minimum(available*ty, room)/np.maximum(rate,EPS))
    qty = (cap - 1./3).astype(F)
    return valid & (qty >= .5)


def snapshot(state, nxt, flags, old, quotes):
    """Simultaneous read only. Each agent tests the same frozen neighbourhood."""
    links = state["friend_id"]
    agents, friends = links.shape
    assert links.min() >= 0
    slots = np.full((agents,agents),-1,np.int16)
    slots[np.arange(agents)[:,None], links] = np.arange(friends)
    tr = state["transparency"]
    bid, ask = nxt["bid"], nxt["ask"]
    stock, need = state["stock"], nxt["need"]
    limit = np.where(flags["retailer"],state["stock_limit"],need)
    # One current basket is consumed and the next is reserved, holding
    # levels fixed. Counterparties have not yet consumed in this snapshot.
    unfilled = need-stock
    spendable = stock-need
    pay = spendable > need+F(1.)
    a,x = np.nonzero(unfilled>=1.)
    learned = flags["learned"]
    base = np.maximum(flags["base"],bid)
    elevated = flags["retailer"] & ~flags["at_floor"]
    tests = {
        **{k:v for k,v in quotes.items() if k != "recorded"},
        "half_learning":np.where(learned,(ask+base)*F(.5),ask),
        "no_learning":np.where(learned,base,ask),
        "excess":np.where(elevated,np.maximum(flags["floor"],bid),ask),
        "undo_floor_rise":np.where(flags["floor_only"],np.maximum(old,bid),ask),
        "half_floor_spread":np.where(flags["at_floor"],(ask+bid)*F(.5),ask),
    }
    paths = {k:np.zeros((len(a),G),np.int16) for k in (
        "actual",*tests,"half_payment_friction","no_friction","matched_friction")}
    for key,price in tests.items():
        assert np.all(price[flags["retailer"]] >= bid[flags["retailer"]])
    for start in range(0,len(a),300):
        i = np.arange(start,min(start+300,len(a)))
        actors = a[i]
        peers = links[actors]
        offered = stock[peers,x[i,None]] > need[peers,x[i,None]]+F(1.)
        j,slot,y = np.nonzero(offered[:,:,None] & pay[actors,None,:] &
                              (stock[peers] < limit[peers]-F(1.)))
        k = i[j]
        u,b,g = a[k],peers[j,slot],x[k]
        assert not np.any(g == y)
        back = slots[b,u]
        tx = tr[u,slot,g]
        ty = np.where(back<0,F(.7),tr[b,back,y])
        values = bid[u,g],ask[b,g],bid[b,y]
        amounts = (spendable[u,y]-need[u,y],stock[b,g]-need[b,g],
                   limit[b,y].astype(float)-stock[b,y],unfilled[u,g])
        def credit(label,mask):
            np.add.at(paths[label],(k[mask],y[mask]),1)
        ok = viable(ask[u,y],*values,tx,ty,*amounts)
        credit("actual",ok)
        for key,price in tests.items():
            changed = price[u,y] != ask[u,y]
            alt = ok.copy()
            alt[changed] = viable(price[u[changed],y[changed]],*(v[changed] for v in values),
                                  tx[changed],ty[changed],*(v[changed] for v in amounts))
            credit(key,alt)
        half = np.where(flags["retailer"][u,y],(1+ty)*F(.5),ty)
        credit("half_payment_friction",viable(ask[u,y],*values,tx,half,*amounts))
        # Match the change in the price bound, not in the stock available.
        matched = np.minimum(1.,ty*ask[u,y]/tests["half_floor_spread"][u,y])
        credit("matched_friction",viable(ask[u,y],*values,tx,matched,*amounts))
        ones = np.ones_like(tx)
        credit("no_friction",viable(ask[u,y],*values,ones,ones,*amounts))

    original = paths.pop("actual")
    before = original > 0
    result = dict(needs=len(a),reachable=count(before.any(axis=1)),routes=count(before),
                  offers=int(original.sum()))
    for label,alt in paths.items():
        after = alt > 0
        added = after & ~before
        novel = added & ~before.any(axis=1,keepdims=True)
        own = {k: count(v) for k,v in dict(
            added=added, lost=before & ~after, added_rare=added[:,:8], added_g0=added[:,0],
            new_needs=novel.any(axis=1), new_needs_rare=novel[:,:8].any(axis=1),
            lost_needs=before.any(axis=1) & ~after.any(axis=1)).items()}
        own["added_agents"] = len(np.unique(a[added.any(axis=1)]))
        own["offer_delta"] = int(alt.sum()-original.sum())
        result[label] = own
    for category in ("retailer","learned","floor_only","at_floor","big"):
        avail = flags[category][a] & pay[a]
        result[category] = dict(possible=count(avail),actual=count(avail & before),
                                rare=count(avail[:,:8]),actual_rare=count((avail & before)[:,:8]))
    return result


def main():
    arms = {seed:run(seed) for seed in SEEDS}
    total = combine(v["updates"] for v in arms.values())
    trades = combine(v["trades"] for v in arms.values())
    windows = combine(v["windows"] for v in arms.values())
    quotes = combine(s for v in arms.values() for s in v["snapshots"].values())
    RESULT.write_text(json.dumps(dict(arms=arms, updates=total, trades=trades, quotes=quotes, windows=windows),
                                 indent=2,allow_nan=False))
    print(trades["consume"])


if __name__ == "__main__":
    _worker_setup(8)
    with AwakeGuard():
        main()
