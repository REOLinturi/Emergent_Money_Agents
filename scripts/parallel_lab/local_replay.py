"""Independent, exhaustive adjudicator for one owner's private inventory choices.

No GPU reductions, incremental row leaders, preselected contacts, outside
prices, or future trades. Reconstruct only *observed* counterpart balances.
A different owner buying an item is not in this actor's information set.
"""
import numpy as np


F=np.float32
EPS=F(1.e-6)


def needs(me,wallet,known,history,clarity,cfg):
    """From all raw observations; preserve the order of the f64 accumulations."""
    base,bid,ask,role,limit,sold,purchases,inflow,made=me
    sources=purchases if cfg[2] else purchases+inflow
    volume=(sources+made).astype(float)
    own=sold.astype(float)
    target=limit.astype(float)
    if np.any(known):
        recent=history[known]
        turn=recent.cumsum(axis=0,dtype=np.float64)[-1]
        sellers=(recent>0).sum(axis=0)
        terms=np.where(recent>0,clarity[known],0.).cumsum(axis=0,dtype=np.float64)[-1]
        flow=np.where(np.maximum(own,volume)>EPS,
                      np.minimum(own,volume)/np.maximum(np.maximum(own,volume),float(EPS)),1.)
        rate=turn/max(1.,cfg[1]*max(cfg[0],1.))
        reliability=terms/np.maximum(sellers,1)*np.sqrt(sellers/known.sum())*np.maximum(flow,.25)*np.minimum(rate,1.)
        scale=np.maximum(np.maximum(turn,np.minimum(own,sources)),max(1.,cfg[1]))
        mask=(sellers>0)&(turn>=cfg[1])&(reliability>float(EPS))&(scale>float(EPS))
        target[mask]+=(cfg[3]*scale*np.minimum(reliability,1.))[mask]
    basic=base.astype(float)
    extra=np.clip(basic*cfg[4],0.,limit) if cfg[4]>EPS else np.zeros_like(target)
    target=np.maximum(target,extra)
    allowed=(sold>made-base)|(target>limit.astype(float)+float(EPS))|((extra>EPS)&(wallet<extra-float(EPS)))
    return np.where(allowed&(wallet<target-basic),np.maximum(0.,target-wallet),0.)


def values(me,shops):
    """Value all x,s,y, including offers not currently available."""
    bid=shops[:,1,:][None,:,:]
    ask=shops[:,2,:].T[:,:,None]
    incoming=shops[:,5,:].T[:,:,None]
    outgoing=shops[:,6,:][None,:,:]
    offered=me[2][None,None,:]
    budget=me[1][:,None,None]
    margin=(bid/np.maximum(ask,EPS))*incoming-offered/np.maximum(budget*outgoing,EPS)
    margin*=me[3][None,None,:]
    margin*=shops[:,3,:].T[:,:,None]
    margin[me[3]==12]/=F(2.)
    np.maximum(margin,0.,out=margin)
    i=np.arange(len(me[0]))
    margin[i,:,i]=0
    return margin


def best(scores,target,stock,me,terms,known,refused):
    """C-order x, slot, y enumeration also defines the exact tie break."""
    x,s=np.nonzero((target[:,None]>0)&known[None,:]&(stock[1:,:].T>terms[:,0,:].T+F(1.)))
    if not len(x):
        return None
    caps=np.where(terms[:,3,:]==11,terms[:,4,:],terms[:,0,:])
    takes=stock[1:,:]<caps-F(1.)
    pays=stock[0]>me[0]+F(1.)
    allowed=pays[None,:]&takes[s]&~refused[x]
    all_scores=np.where(allowed,scores[x,s],F(0.))
    index=int(all_scores.argmax())
    i,y=divmod(index,len(pays))
    if not all_scores[i,y]>0:
        return None
    return int(x[i]),int(s[i]),int(y),float(all_scores[i,y]),float(target[x[i]])


def verify(arrays,n,k,events,after,indices):
    """after[j] = the two quoted balances observed by the active owner
    after the j-th successful settlement or availability correction.
    """
    ids,cfg,raw,image=arrays
    if len(events)!=len(after) or not np.isfinite(after).all():
        raise ValueError("Missing or unusable private observation")
    accounts=[]
    for i in indices:
        me=raw.reshape(len(ids),-1)[i,:9*n].reshape(9,n).copy()
        other=raw.reshape(len(ids),-1)[i,9*n:].reshape(k,1+8*n)
        known=other[:,0]>=0.
        shops=other[:,1:].reshape(k,8,n)
        history=shops[:,7,:].copy()
        held=image.reshape(len(ids),k+1,n)[i].copy()
        prices=values(me,shops)
        refused=np.zeros((n,n),dtype=bool)
        indices_here=np.flatnonzero(events[:,0]==ids[i])
        stale=0
        for seq,j in enumerate([*indices_here,None]):
            target=needs(me,held[0],known,history,shops[:,5,:],cfg)
            offer=best(prices,target,held,me,shops,known,refused)
            if j is None:
                if offer is not None:
                    raise ValueError(f"{ids[i]} stopped with a live proposal {offer}")
                break
            e=events[j]
            x,s,y,reason=map(int,e[3:7])
            wanted=(x,s,y,float(e[7]),float(e[8]))
            if not offer or offer[:4]!=wanted[:4] or not np.isclose(offer[4],wanted[4],rtol=2.e-14,atol=1.e-12):
                raise ValueError(f"Different choice: {ids[i]} at {seq}, host={offer} device={wanted}")
            if reason==7:
                stale+=1
                held[s+1,[x,y]]=after[j]
                continue
            if reason!=0:
                refused[x,y]=True
                continue
            q,rate,tx,ty=e[9:]
            pay=q*rate
            held[0,x]+=q
            held[0,y]-=pay/max(ty,float(EPS))
            held[s+1,[x,y]]=after[j]
            history[s,y]+=F(1.)
            me[6,x]+=F(q)
            me[7,x]+=F(q)
            me[5,y]+=F(pay)
            if target[x]-q>=1. and held[0,y]<1.:
                refused[x,y]=True
        accounts.append(dict(id=int(ids[i]),decisions=len(indices_here),stale=stale,terminal=True))
    return accounts
