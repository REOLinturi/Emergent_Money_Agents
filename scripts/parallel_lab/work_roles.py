"""Conservative same-day relay diagnostics outside the decision loop.

An item can be traced through balances without assigning fungible lots.
We give every possible alternative explanation the benefit of the doubt:
all initial stock, all own output, all possible returns to the same person,
including receipts too late to use. Only the remaining *delivered* amount
requires someone else's supply. Closer to a lower bound than a money index.
"""
import numpy as np


def time_use(output, speed, budget):
    if (output.shape != speed.shape or output.ndim != 2 or not output.size or
            not np.isfinite(output).all() or not np.isfinite(speed).all() or
            not np.isfinite(budget) or budget<=0. or np.any(output<0.) or np.any(speed<=0.)):
        raise ValueError("Invalid production observations")
    work=output.astype(float)/np.maximum(speed,np.float32(1.e-6))
    main=work.max(axis=1)
    total=work.sum(axis=1)
    share=np.divide(main,total,out=np.zeros_like(total),where=total>0.)
    # Time per unit is taken before the day's learning update. Work omits
    # switching, relative to the whole time endowment unless stated otherwise.
    return dict(main_budget=float(main.mean()/budget),main_work=float(share.mean()),
                over_half=float(np.mean(main>.5*budget)),over_nine=float(np.mean(main>.9*budget)),
                active_work=float(total.mean()/budget),max_budget=float(total.max()/budget),
                over_budget=int(np.sum(total>budget*1.00001)))


def links(a,b,g,n,m):
    """Use int64 throughout: the full person x person x good key exceeds int32."""
    owner=np.asarray(a,dtype=np.int64)
    return (owner*m+g)*n+b


def overlap(sent, amounts, received, quantities, n, size):
    """Maximum possibly bookable return, by owner, product and counterparty."""
    if len(sent)==0 or len(received)==0:
        return np.zeros(size)
    keys, group=np.unique(np.concatenate((sent,received)),return_inverse=True)
    split=len(sent)
    inverse=group.ravel()
    issued=np.bincount(inverse[:split],weights=amounts,minlength=len(keys))
    inbound=np.bincount(inverse[split:],weights=quantities,minlength=len(keys))
    return np.bincount(keys//n,weights=np.minimum(issued,inbound),minlength=size)


def interval(sent,qty,receipts,received,n,m,available):
    size=n*m
    to=np.bincount(sent//n,weights=qty,minlength=size).astype(float,copy=False).reshape(n,m)
    incoming=np.bincount(receipts//n,weights=received,minlength=size).astype(float,copy=False).reshape(n,m)
    refund=overlap(sent,qty,receipts,received,n,size).reshape(n,m)
    slack=1.e-6+2.e-10*(available+to+incoming)
    if np.any(to>available+incoming+slack):
        raise ValueError("Delivered more than possibly on hand")
    forced=np.maximum(0.,to-available-slack)
    across=np.maximum(0.,forced-refund)
    result={}
    for name,group in (("all",slice(None)),("rare",slice(0,(m+3)//4)),("other",slice((m+3)//4,None))):
        def total(x):
            return float(x[:,group].sum())
        flow=to[:,group].sum(axis=0)
        low=across[:,group].sum(axis=0)
        result[name]=dict(out=total(to),relay=total(forced),cross=total(across),
                          positions=int(np.sum(to[:,group]>0.)),
                          obliged=int(np.sum(across[:,group]>0.)),
                          people=int(np.sum(np.any(across[:,group]>0.,axis=1))),
                          active=int(np.sum(flow>0.)),
                          mean_good=float(np.divide(low,flow,out=np.zeros_like(flow),where=flow>0.).mean()))
    return result


def relay(t, opening, made, closed=None):
    """Both barter legs, then only net payments for the owner's direct basket."""
    n,m=opening.shape
    if (m<2 or made.shape!=opening.shape or (opening<0.).any() or (made<0.).any() or
            not np.isfinite(made).all() or not np.isfinite(opening).all()):
        raise ValueError("Invalid resources")
    a,b,x,y=(t[k] for k in ("actor","peer","x","y"))
    pre=a<b if closed is None else ~np.asarray(closed,dtype=bool)
    if not (pre.shape==a.shape and np.all(a!=b) and np.all(x!=y)):
        raise ValueError("Invalid trading order or goods")
    pay=~t["inventory"]
    # Physical goods cross in both directions. Count net arrivals only.
    # An initiator's same-day direct consumption can never be resold.
    ys=links(a,b,y,n,m)
    yr=links(b,a,y,n,m)
    send=np.concatenate((ys,links(b,a,x,n,m)))
    amounts=np.concatenate((t["y_net"],t["x_net"]))
    get=np.concatenate((yr,links(a[~pay],b[~pay],x[~pay],n,m)))
    gains=np.concatenate((t["y_net"],t["x_net"][~pay]))
    available=opening+made.astype(float)*(1.+2.e-6)
    return dict(transfer=interval(send,amounts,get,gains,n,m,available),
                payment=interval(ys[pay],t["y_net"][pay],yr[pre],t["y_net"][pre],n,m,opening))
