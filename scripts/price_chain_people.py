"""Identify who handles delivered volumes without conditioning on their future wealth."""
import numpy as np

from scripts.price_chain_events import LONG, RETURN, UNKNOWN
from scripts.price_network_stats import tails, ranks, corr


POSITIONS = ("origin","first_relay","onward","last_relay","consumer","mediated_consumer")


def positions(lots, n):
    ids = lots["route"]
    length = lots["length"].astype(int)
    i = np.arange(len(lots))
    several = length>=3
    onward = length>=4
    q = lots["qty"]
    return {
        "origin":np.bincount(ids[:,0],weights=q,minlength=n),
        "first_relay":np.bincount(ids[several,1],weights=q[several],minlength=n),
        "onward":np.bincount(ids[onward,1],weights=q[onward],minlength=n),
        "last_relay":np.bincount(ids[i[several],length[several]-2],weights=q[several],minlength=n),
        "consumer":np.bincount(ids[i,length-1],weights=q,minlength=n),
        "mediated_consumer":np.bincount(ids[i[several],length[several]-1],weights=q[several],minlength=n)}


def earlier_groups(panels, network):
    first = {k:v[:len(v)//2].mean(axis=0) for k,v in panels.items()}
    first.update(partners=network["partners"],breadth=network["effective"])
    return {f"{k}_{label}":tails(sign*v) for k,v in first.items()
            for label,sign in (("top",-1),("bottom",1))}


def follow(lots, n, middle, groups):
    clean = lots[((lots["flags"]&(LONG|RETURN|UNKNOWN))==0)&(lots["length"]>=2)]
    early = positions(clean[clean["tick"]<=middle],n)
    # Strictly new supply: not a release of stock acquired before stratification.
    fresh = positions(clean[clean["birth"]>middle],n)
    result = {}
    for job,q in fresh.items():
        prev = early[job]
        workers = prev>0
        total = q.sum()
        # If fewer than 10% participated, don't count tied, previously inactive
        # households among the leading merchants; record their inclusion weight.
        leaders = tails(-prev)*workers
        positive = q>0
        item = dict(total=float(total),intercept=float(leaders.mean()),
                    participants=int(positive.sum()),both=int((workers&positive).sum()),
                    again=float(q@workers),leader=float(q@leaders),
                    largest=float(q.max()),top=float(q@tails(-q)))
        item["effective"] = float(total**2/(q@q)) if total else 0.
        item["persistence"] = corr(ranks(prev),ranks(q))
        item.update({k:float(q@indicator) for k,indicator in groups.items()})
        result[job] = item
    for a,b in (("origin","consumer"),("first_relay","last_relay"),("last_relay","mediated_consumer")):
        np.testing.assert_allclose(result[a]["total"],result[b]["total"],rtol=1.e-9,atol=1.e-7)
    return result
