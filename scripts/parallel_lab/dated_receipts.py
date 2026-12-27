"""Verify the trading day directly from posted receipts, in posting order.

The compact trading log is indexed by household, not by time. On a
concurrent day both private quotes and the household's consumption opening
depend on which passive receipts came before its own turn. An id comparison
is not sufficient for a shuffled day.
"""
import hashlib

import numpy as np

from emergent_money.consumption_metrics import actual_basket
from scripts.price_material_audit import allocation, EPS
from scripts.price_target_material import outcomes


def serial(rows, n):
    """Known posting order in the nonconcurrent reference only."""
    a=rows["actor"].astype(np.int64)
    if np.any(a<0) or np.any(a>=n) or np.any(a[1:]<a[:-1]):
        raise ValueError("Not a serial log")
    local=np.arange(len(a))-np.searchsorted(a,a)
    return np.arange(n),np.column_stack((a,local,(rows["peer"]<a).astype(np.int64)))


def order(rows, calendar, slips, n):
    if (calendar.shape!=(n,) or not np.issubdtype(calendar.dtype,np.integer) or
            not np.array_equal(np.sort(calendar),np.arange(n))):
        raise ValueError("Unusable daily permutation")
    if slips.shape!=(len(rows),3) or not np.issubdtype(slips.dtype,np.integer):
        raise ValueError("Invalid receipt index")
    a,b=rows["actor"],rows["peer"]
    owner,local,already=slips.T
    if (np.any(a[1:]<a[:-1]) or np.any(a==b) or np.any(a<0) or np.any(b<0) or np.any(a>=n) or
        np.any(b>=n) or np.any(owner<0) or np.any(owner>=n) or np.any(local<0)):
        raise ValueError("Receipt assigned to the wrong trader")
    first=np.searchsorted(a,np.arange(n))
    seq=first[owner]+local
    if (not np.array_equal(np.sort(seq),np.arange(len(rows))) or not np.array_equal(a[seq],owner)
            or np.any(seq[np.argsort(owner,kind="stable")]!=np.arange(len(rows)))):
        raise ValueError("Repeated, lost or reversed owner receipt")
    ranks=np.empty(n,dtype=np.int64)
    ranks[calendar]=np.arange(n)
    closed=ranks[b]<ranks[a]
    if not np.array_equal(closed[seq],already):
        raise ValueError("Counterparty phase inconsistent with direct dependencies")
    # For a given passive party, no pre-turn delivery can follow an
    # after-turn delivery, even if it did not itself purchase anything.
    t=np.arange(len(rows))
    pre=np.full(n,-1)
    post=np.full(n,len(rows))
    np.maximum.at(pre,b[seq],np.where(already,-1,t))
    np.minimum.at(post,b[seq],np.where(already,t,len(rows)))
    own_first=np.full(n,len(rows))
    own_last=np.full(n,-1)
    np.minimum.at(own_first,owner,t)
    np.maximum.at(own_last,owner,t)
    if np.any((pre>=post)|(pre>=own_first)|(post<=own_last)):
        raise ValueError("Passive trade inside or across its own turn")
    return seq,closed


def chronology(initial, rows, seq, closed):
    """Apply each two-sided net credit and gross debit in posting order."""
    a,b,x,y=[rows[k][seq] for k in ("actor","peer","x","y")]
    px,py,dx,dy=[rows[k][seq] for k in ("x_net","y_net","x_gross","y_gross")]
    opening=initial.copy()
    delta=np.zeros_like(initial)
    p=~closed[seq]
    np.add.at(opening,(b[p].repeat(2),np.column_stack((x[p],y[p])).ravel()),
              np.column_stack((-dx[p],py[p])).ravel())
    if not np.isfinite(opening).all() or np.any(opening<0.):
        raise ValueError("Impossible household opening")
    people=np.column_stack((a,b)).ravel().repeat(2)
    cells=np.column_stack((x,y,x,y)).ravel()
    changes=np.column_stack((px,-dy,-dx,py)).ravel()
    np.add.at(delta,(people,cells),changes)
    return opening,delta


def verify(e,initial,skill,rows,calendar,slips):
    cfg=e.config
    if cfg.experimental_consumption_rule!="proportional" or not cfg.experimental_stock_f64:
        raise ValueError("This audit expects precise stocks and the proportional rule")
    seq,closed=order(rows,calendar,slips,len(initial))
    opening,delta=chronology(initial,rows,seq,closed)
    s=e.state
    target,booked=actual_basket(s,e.backend,cfg)
    starting=np.minimum(target,opening)
    demand=target-starting.astype(np.float32)
    direct=np.zeros_like(initial)
    use=~rows["inventory"]
    own=(rows["actor"][use],rows["x"][use])
    np.add.at(direct,own,rows["x_net"][use])
    np.subtract.at(demand,own,rows["x_net"][use].astype(np.float32))
    small=(direct>0)&(demand<np.float32(cfg.min_trade_quantity))
    crumbs=np.where(small,demand.clip(min=0),0.)
    demand[small]=0
    speed=np.maximum(skill,EPS)
    budget=np.float32(cfg.cycle_time_budget)
    made,_,_,_,spent=allocation(demand,s.base_need,target,speed,budget,False)
    np.testing.assert_allclose(demand-made,s.need,rtol=3e-6,atol=2e-5)
    physical=starting+direct+made
    np.testing.assert_allclose(booked-physical,crumbs,rtol=0.,atol=1.e-6+3.e-6*float(target.max()))
    material=initial+delta+s.produced_this_period.astype(float)-s.spoilage-s.stock
    difference=np.abs(material-physical)
    allowance=1.e-5+2.e-6*(s.produced_this_period.astype(float)+s.spoilage)
    if not np.isfinite(difference).all() or np.any(difference>allowance):
        raise ValueError("Inconsistent dated material accounts")
    total=(s.produced_this_period.astype(float)/speed).sum(axis=1)
    if np.any(spent>total+1.e-5*float(budget)):
        raise ValueError("Unrecorded own production")
    result=dict(delivered=outcomes(physical,s.base_need,target),
                balance=dict(max_balance_share=float((difference/allowance).max()),
                             max_balance=float(difference.max())),
                order_sha=hashlib.sha256(slips.tobytes()).hexdigest(),
                calendar_sha=hashlib.sha256(calendar.tobytes()).hexdigest(),
                before=int(np.sum(~closed)),after=int(closed.sum()),
                ordered=int(np.sum(seq==np.arange(len(rows)))))
    return closed,result
