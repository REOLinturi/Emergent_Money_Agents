"""Direct graph scheduling and matched population stress tests.

A regular lift replaces each agent by r copies. For each unordered edge use
one cyclic permutation of the copies of its endpoints, and use its inverse
for the reverse edge. No extra friendships, changes of slot, or preferential
access to prices. It is a computational fixture, not a population forecast.
"""
import numpy as np


def reverse_slots(links):
    n,k=links.shape
    if not n or not k or links.dtype!=np.int32 or np.any(links < -1) or np.any(links>=n):
        raise ValueError("Invalid links")
    a,s=np.nonzero(links>=0)
    b=links[a,s].astype(np.int64)
    keys=a.astype(np.int64)*n+b
    order=np.argsort(keys)
    sorted_keys=keys[order]
    if np.any(a==b) or np.any(np.diff(sorted_keys)==0):
        raise ValueError("Self or duplicate link")
    reverse=np.full_like(links,-1)
    if len(keys):
        wanted=b*n+a
        i=np.minimum(np.searchsorted(sorted_keys,wanted),len(keys)-1)
        ok=sorted_keys[i]==wanted
        reverse[a[ok],s[ok]]=s[order[i[ok]]]
    return reverse


def lift(base, r, seed):
    if r<1 or r*len(base)>1<<24:
        raise ValueError("Invalid lift")
    n,k=base.shape
    reverse=reverse_slots(base)
    if r==1:
        return base.copy(),reverse
    a,s=np.nonzero(base>=0)
    b=base[a,s].astype(np.int64)
    pairs=np.minimum(a,b)*np.int64(n)+np.maximum(a,b)
    distinct,index=np.unique(pairs,return_inverse=True)
    offsets=np.random.default_rng(seed).integers(0,r,size=len(distinct))[index.ravel()]
    offsets=np.where(a<b,offsets,-offsets)
    result=np.full((n*r,k),-1,dtype=np.int32)
    for i in range(r):
        result[a+i*n,s]=b+((i+offsets)%r)*n
    back=np.tile(reverse,(r,1))
    both=reverse[a,s]>=0
    for i in range(r):
        target=result[a[both]+i*n,s[both]]
        if not np.array_equal(result[target,reverse[a[both],s[both]]],a[both]+i*n):
            raise ValueError("Reverse tie changed")
    return result,back


def fast_batches(links, seed, max_width):
    """Same permutation, first-fit colour and service order as batches.

    One streaming pass in Rust. Returning incoming counts here is for
    profiling only. Owners are never given access to the schedule.
    """
    from emergent_money.legacy_search_backend import _load_native_search_module

    if not 1 <= max_width <= 8192:
        raise ValueError("Invalid service width")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(links)).astype(np.int32)
    native = _load_native_search_module()
    if not hasattr(native, "lab_directed_groups"):
        raise ValueError("Rebuild the separate parallel laboratory extension")
    colour, degrees = native.lab_directed_groups(links, perm)
    return _groups(rng, perm, colour, max_width, degrees)


def batches(links,back,policy,seed,max_width):
    """Preserve every direct precedence, or only exclude direct co-service.

    A bound on the number *simultaneously* serviced does not bound the
    number of people or options served. No economic data enter the order.
    """
    if policy not in ("precedence","colour") or not 1<=max_width<=8192 or back.shape!=links.shape:
        raise ValueError("Unknown group selection")
    n=len(links)
    rng=np.random.default_rng(seed)
    perm=rng.permutation(n).astype(np.int32)
    rank=np.empty(n,np.int32)
    rank[perm]=np.arange(n,dtype=np.int32)
    # Keep one edge even for an asymmetric contact. Direct dependencies
    # run both ways, but cannot expose extra neighbours in the simulation.
    a,s=np.nonzero(links>=0)
    b=links[a,s]
    keep=(a<b)|(back[a,s]<0)
    u=rank[a[keep]]
    v=rank[b[keep]]
    early,late=np.minimum(u,v),np.maximum(u,v)
    previous=early[np.argsort(late)]
    offsets=np.r_[0,np.bincount(late,minlength=n).cumsum()]
    colour=np.empty(n,dtype=np.int32)
    if policy=="precedence":
        for i in range(n):
            seen=previous[offsets[i]:offsets[i+1]]
            colour[i]=1+colour[seen].max(initial=-1)
    else:
        for i in range(n):
            seen=previous[offsets[i]:offsets[i+1]]
            used=colour[seen]
            colour[i]=np.bincount(used,minlength=len(seen)+1).argmin()
    if np.any(colour[early]==colour[late]) or (policy=="precedence" and np.any(colour[early]>=colour[late])):
        raise ValueError("Owner and passive seller in the same group or wrong direct order")
    degrees=np.bincount(links[links>=0],minlength=n)
    return _groups(rng,perm,colour,max_width,degrees,policy,early,late)


def _groups(rng,perm,colour,max_width,degrees,policy="colour",early=None,late=None):
    n=len(perm)
    sizes=np.bincount(colour)
    cuts=sizes.cumsum()
    ordered=np.argsort(colour,kind="stable")
    groups=[]
    # Randomly order colours so that a high- or low-degree individual
    # is not granted first service just by the partitioning method.
    route=rng.permutation(len(sizes)) if policy=="colour" else np.arange(len(sizes))
    for j in route:
        selected=perm[ordered[cuts[j]-sizes[j]:cuts[j]]]
        for lo in range(0,len(selected),max_width):
            groups.append(np.sort(selected[lo:lo+max_width]))
    done=np.concatenate(groups)
    if not np.array_equal(np.sort(done),np.arange(n)) or any(not len(g) for g in groups):
        raise ValueError("Incomplete service")
    grade=np.empty(n,np.int32)
    grade[done]=np.repeat(np.arange(len(groups)),[len(g) for g in groups])
    timing=np.corrcoef(grade,degrees)[0,1] if grade.std()>0 and degrees.std()>0 else 0.
    widths=np.array([len(g) for g in groups])
    return groups,dict(groups=len(groups),colours=len(sizes),edges=None if late is None else len(late),
        mean=float(widths.mean()),median=float(np.median(widths)),peak=int(widths.max()),
        median_for_owner=float(np.median(np.repeat(widths,widths))),
        degree_vs_order=float(timing),ordered_share=float(np.mean(grade[perm[early]]<grade[perm[late]])) if early is not None and len(early) else None,
        mean_friends=float(degrees.sum()/n),unique_degrees_max=int(degrees.max()))


def lift_groups(base,links,seed,width):
    """Reuse a valid colouring of the base graph, not its encounter results.

    A directed arc in the lift always projects to a directed arc of the base.
    This schedule measures a repeated workload, not an ordinary colourer on
    an arbitrary million-person graph. Verify every expanded owner's edges.
    """
    n,k=base.shape
    copies=len(links)//n
    if copies*n!=len(links) or copies<1:
        raise ValueError("Invalid fixture")
    groups,stats=batches(base,reverse_slots(base),"colour",seed,min(n,8192))
    if n>8192 and stats["groups"]!=stats["colours"]:
        raise ValueError("Do not split colours before expansion")
    rng=np.random.default_rng(seed+267)
    out=[]
    colours=np.empty(n,np.int32)
    for i,group in enumerate(groups):
        colours[group]=i
        all_ids=(np.arange(copies,dtype=np.int32)[:,None]*n+group).ravel()
        rng.shuffle(all_ids)
        for start in range(0,len(all_ids),width):
            out.append(np.sort(all_ids[start:start+width]))
    order=np.concatenate(out)
    if not np.array_equal(np.sort(order),np.arange(len(links))):
        raise ValueError("Missing or repeated agent")
    where=np.empty_like(order)
    where[order]=np.repeat(np.arange(len(out)),[len(g) for g in out])
    received=np.zeros(len(links),np.int64)
    for lo in range(0,len(links),n):
        row=links[lo:lo+n]
        valid=row>=0
        if not np.array_equal(np.where(valid,row%n,-1),base):
            raise ValueError("An owner has a new contact")
        if np.any((colours[row%n]==colours[:,None]) & valid):
            raise ValueError("Active buyer also a direct counterparty")
        if np.any((where[row]==where[lo:lo+n,None]) & valid):
            raise ValueError("Unsafe ordering")
        received+=np.bincount(row[valid],minlength=len(links))
    lengths=np.array(list(map(len,out)))
    corr=float(np.corrcoef(where,received)[0,1]) if where.std()>0 and received.std()>0 else 0.
    stats.update(edges=stats["edges"]*copies,groups=len(out),mean=float(lengths.mean()),
                 median=float(np.median(lengths)),peak=int(lengths.max()),degree_vs_order=corr,
                 median_for_owner=float(np.median(np.repeat(lengths,lengths))),
                 unique_degrees_max=int(received.max()),base_order=True)
    return out,stats
