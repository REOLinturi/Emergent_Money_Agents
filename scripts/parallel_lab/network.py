"""Read-only network diagnostics. Never supplies indirect information to a search."""
import numpy as np
from scripts.parallel_lab.population import reverse_slots
from scripts.parallel_lab.scale_memory import graph_stats


def snapshot(e):
    prior=getattr(e,"_desk_scores",None)
    links=e.state.friend_id.copy()
    scores=np.zeros(links.shape) if prior is None else prior.copy().reshape(links.shape)
    return links,scores


def inspect(e,opening,rows,log,prices,closed):
    mode=getattr(e,"_desk_mode","Reference")
    ids,scores=opening
    n,k=ids.shape
    back=reverse_slots(ids)
    a,p,x,y=[rows[field].astype(np.int64) for field in ("actor","peer","x","y")]
    index=log[log[:,6]==0,4].astype(np.int64)
    graph=graph_stats(e.state.friend_id)
    incoming=np.bincount(p,minlength=n)
    graph.update(received_max=int(incoming.max()),received_none=int(np.sum(incoming==0)),
                 top_one_pct_sales=float(np.sort(incoming)[-max(n//100,1):].sum()/max(1,len(a))),
                 active_swaps=int(len(a)))
    if mode=="Reference":
        return graph
    if not np.array_equal(ids[a,index],p):
        raise ValueError("Bought outside direct outgoing connections")
    reciprocal=back[a,index]
    missing=reciprocal<0
    revisions=e._desk_revisions
    if revisions[0]!=int(missing.sum()) or revisions[1]!=int((~missing).sum()):
        raise ValueError("One-way sales not counted correctly")
    if n<=k:
        raise ValueError("Insufficient independent owners")
    saved=e.state.friend_id
    changed=ids!=saved
    if np.any(np.sum(changed,axis=1)>1) or np.any((saved<0)&changed):
        raise ValueError("An owner changed more than one association")
    changed_ids,slots=np.nonzero(changed)
    nominees=saved[changed]
    if (len(nominees)!=sum(revisions[2:4]) or
            np.any((ids[changed_ids]==nominees[:,None]))):
        raise ValueError("No genuine owner selection")
    known=np.sum(ids>=0,axis=1)
    if np.any((known<k)&(np.sum(saved>=0,axis=1)!=known+1)):
        raise ValueError("Did not first fill an unused slot")
    if (np.any(e.state.friend_sold[changed]!=0) or
            np.any(e.state.friend_purchased[changed]!=0) or
            np.any(e.state.transparency[changed]!=np.float32(e.config.initial_transparency))):
        raise ValueError("New contact inherited history")
    graph.update(before_one_way_trades=int(missing.sum()),counted_incoming=revisions[1],
                 random_added=revisions[2],caller_added=revisions[3],replaced_used=revisions[4],
                 caller_replacing=revisions[5],distinct_callers=revisions[6])
    if mode=="Visits":
        return graph
    if mode not in ("Own","Both"):
        raise ValueError("Unknown benefit rule")
    bid,ask=prices
    scores*=e.config.activity_discount
    price=np.where(rows["inventory"],np.minimum(bid[a,x],ask[a,x]),bid[a,x])
    mine=price*rows["x_net"]-ask[a,y]*rows["y_gross"]
    np.add.at(scores,(a,index),mine)
    candidates={}
    if mode=="Both":
        paid=np.where(closed,e.state.purchase_price[p,y],bid[p,y])
        give=np.where(closed,e.state.sales_price[p,x],ask[p,x])
        their=paid*rows["y_net"]-give*rows["x_gross"]
        present=~missing
        np.add.at(scores,(p[present],reciprocal[present]),their[present])
        # Only one actor addresses any given owner at a time; sort by dyad.
        # All of its own receipts occur in original order within that dyad.
        for buyer,seller,value in zip(a[missing],p[missing],their[missing]):
            key=(seller,buyer)
            candidates[key]=candidates.get(key,0.)+value
    if len(candidates)!=revisions[6]:
        raise ValueError("Personal candidate set disagrees")
    best=np.zeros(n)
    for (seller,buyer),v in candidates.items():
        best[seller]=max(v,best[seller])
    held=scores[changed]
    full=known[changed_ids]==k
    if not np.allclose(held[full],scores[changed_ids[full]].min(1),rtol=2.e-13,atol=1.e-10):
        raise ValueError("Did not remove least useful connection")
    wanted=best[changed_ids]
    won=wanted>np.where(full,held,0.)
    observed=np.array([candidates.get((seller,candidate),0.) for seller,candidate in zip(changed_ids,nominees)])
    if not np.allclose(observed[won],wanted[won],rtol=2.e-13,atol=1.e-10) or won.sum()!=revisions[3]:
        raise ValueError("Nominee was not the best observed incoming customer")
    scores[changed]=np.where(won,wanted,0.)
    np.testing.assert_allclose(scores.ravel(),e._desk_scores,rtol=2.e-13,atol=1.e-10)
    return graph
