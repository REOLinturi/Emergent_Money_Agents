"""What reached a final user, not how many times a unit changed hands."""
import numpy as np

from scripts.price_chain_events import UNKNOWN, RETURN, LONG, PAYMENT, DIRECT

CUTS = {"strict": (3.,2.,2.), "loose": (2.,1.5,1.5)}
TASKS = ("collector","wholesaler","distributor","combined")


def diversity(agents, neighbors, weight, n):
    """Effective number of people; split lots and repeated sales to one count together."""
    if len(agents)==0:
        return np.zeros(n)
    key, ids = np.unique(agents.astype(np.int64)*n+neighbors,return_inverse=True)
    by_edge = np.bincount(ids,weights=weight)
    amount = np.bincount(key//n,weights=by_edge,minlength=n)
    return amount**2 / np.where(amount>0,np.bincount(key//n,weights=by_edge**2,minlength=n),1.)


def edge_ids(r, k, n):
    return r[:,k].astype(np.int64)*n+r[:,k+1]


def stages(r,len_,w,n):
    """Each position's incoming and outgoing people are inferred from the same lots."""
    last = len_.astype(int)-1
    rows = np.arange(len(r))
    items = {}
    for key,idx in (("first",np.full(len(r),1)), ("last",last-1)):
        mask = last>=2
        i,j = rows[mask],idx[mask]
        who = r[i,j]
        items[key] = (diversity(who,r[i,j-1],w[mask],n),diversity(who,r[i,j+1],w[mask],n))
    mid,step = np.nonzero((np.arange(r.shape[1])[None,:]>=2) &
                          (np.arange(r.shape[1])[None,:]<last[:,None]-1))
    items["inside"] = (diversity(r[mid,step],r[mid,step-1],w[mid],n),
                       diversity(r[mid,step],r[mid,step+1],w[mid],n))
    items["mid"],items["step"] = mid,step
    return items


def identify(r,len_,s,threshold,n):
    num,ratio,mid = threshold
    supply, dispatch = s["first"]
    receive, demand = s["last"]
    inward, outward = s["inside"]
    eps = 1.e-10
    actors = dict(collector=(supply+eps>=num)&(supply+eps>=ratio*dispatch),
                  distributor=(demand+eps>=num)&(demand+eps>=ratio*receive),
                  wholesaler=(inward+eps>=mid)&(outward+eps>=mid))
    rows = np.arange(len(r))
    last = len_.astype(int)-1
    only = last==2
    who = r[only,1]
    direct_in = diversity(who,r[only,0],s["w"][only],n)
    direct_out = diversity(who,r[only,2],s["w"][only],n)
    actors["combined"] = (direct_in+eps>=num)&(direct_out+eps>=num)
    flags = dict(collector=(last>=2)&actors["collector"][r[:,1]],
                 distributor=(last>=2)&actors["distributor"][r[rows,last-1]],
                 wholesaler=np.zeros(len(r),bool), combined=only&actors["combined"][r[:,1]])
    over = s["mid"]
    used = actors["wholesaler"][r[over,s["step"]]]
    flags["wholesaler"][over[used]] = True
    flags["collected_onward"] = flags["collector"]&(last>=3)
    flags["distributed_onward"] = flags["distributor"]&(last>=3)
    both = flags["collector"]&flags["distributor"]
    flags["short"] = both&(last==3)
    flags["converge_diverge"] = both&(last>=3)
    flags["full"] = both&flags["wholesaler"]&(last>=4)
    return actors,flags


def repeated(r, length, s, previous, actors, flags, n):
    """The same individuals must perform the same functions on these paths in both halves."""
    again = {k:v&previous["roles"][k] for k,v in actors.items()}
    active = {k:int(v.sum()) for k,v in again.items()}
    last = length.astype(int)-1
    stable = np.ones(len(r),bool)
    match = np.ones(len(r),bool)
    for k in range(r.shape[1]-1):
        keep = last>k
        if not keep.any():
            break
        match[keep] &= np.isin(edge_ids(r[keep],k,n),previous["edges"])
    stable &= again["collector"][r[:,1]]
    stable &= again["distributor"][r[np.arange(len(r)),last-1]]
    stable_inside = np.zeros(len(r),bool)
    over = s["mid"]
    stable_inside[over[again["wholesaler"][r[over,s["step"]]]]] = True
    return active,dict(
        known_edges=match&(last>=2),stable_ends=flags["converge_diverge"]&stable,
        stable_full=flags["full"]&stable&stable_inside,
        stable_full_edges=flags["full"]&stable&stable_inside&match,
        stable_short_edges=flags["short"]&stable&match,
        stable_combined=flags["combined"]&again["combined"][r[:,1]],
        stable_collector=flags["collector"]&again["collector"][r[:,1]],
        stable_distributor=flags["distributor"]&again["distributor"][r[np.arange(len(r)),last-1]])


def coincidence(last,paid,w,flags):
    """Mix *roles* on units within a product, length and payment class, not the trades."""
    key = 2*last + paid
    total = np.bincount(key,weights=w,minlength=26).astype(float)
    expected = total.copy()
    for task in ("collector","distributor","wholesaler"):
        volume = np.bincount(key,weights=w*flags[task],minlength=26)
        expected *= volume/np.where(total>0,total,1.)
        if task=="distributor":
            coupled = float(expected[6:].sum())
    return dict(independent_ends=coupled,independent_full=float(expected[8:].sum()))


def established(r,length,s,previous):
    """Forecast roles using the first half only, before seeing second-half deliveries."""
    last = length.astype(int)-1
    roles = previous["roles"]
    mid = s["mid"]
    used = roles["wholesaler"][r[mid,s["step"]]]
    inside = np.zeros(len(r),bool)
    inside[mid[used]] = True
    ends = ((last>=3)&roles["collector"][r[:,1]]&
            roles["distributor"][r[np.arange(len(r)),last-1]])
    return dict(prior_ends=ends,prior_full=ends&inside,
                prior_combined=(last==2)&roles["combined"][r[:,1]])


def grouped_batch(serial,source,center,w,n):
    """Effective number of different upstream origins or terminal users within one transfer."""
    if not len(serial):
        return np.empty(0)
    if np.any(serial==0):
        raise ValueError("Missing transfer id")
    keys,ids = np.unique(serial,return_inverse=True)
    _,by_person = np.unique(ids.astype(np.int64)*n+source,return_inverse=True)
    if len(np.unique(ids.astype(np.int64)*n+center))!=len(keys):
        raise ValueError("Transfer assigned to multiple physical senders or receivers")
    weight = np.bincount(by_person,weights=w)
    total = np.bincount(ids,weights=w)
    denom = np.bincount(ids,weights=w*weight[by_person])
    return (total**2/np.maximum(denom,1.e-300))[ids]


def batches(rows,r,last,w,n):
    """Second leg is the collector's sale; penultimate is the distributor's receipt."""
    eligible = last>=3
    k = np.flatnonzero(eligible)
    a = rows["second"][k]
    b = rows["penultimate"][k]
    if (np.any(a>b) or np.any((a==b)!=(last[k]==3)) or np.any(b>=rows["latest"][k])):
        raise ValueError("Bad transfer ids or chronology")
    inward = grouped_batch(a,r[k,0],r[k,1],w[k],n)
    outward = grouped_batch(b,r[k,last[k]],r[k,last[k]-1],w[k],n)
    mixed = np.zeros(len(rows),bool)
    split = np.zeros(len(rows),bool)
    # Require the equivalent of at least two half-sized lots (allow some asymmetry).
    mixed[k] = inward>=1.5-1.e-10
    split[k] = outward>=1.5-1.e-10
    return mixed,split


def mass(flags,w):
    return {k:float(w[v].sum()) for k,v in flags.items()}


def origin_stats(r,last,w,contacts,meetings,n):
    """Lifetime of a route is bounded by the observation window, not the population history."""
    a = r[:,0].astype(np.int64)
    b = r[np.arange(len(r)),last]
    volumes = np.bincount(a,weights=w,minlength=n)
    total = w.sum()
    best = int(volumes.argmax())
    links = np.unique(a*n+b)
    counts = np.bincount(links//n,minlength=n)
    tied = meetings[a,b] | meetings[b,a]
    seen = contacts[a,b] | contacts[b,a]
    if np.any(~tied & (last==1)):
        raise ValueError("A direct transfer lacks a settled dyad")
    return dict(origins=int((volumes>0.).sum()),
                effective=float(total**2/(volumes@volumes)) if total else None,
                concentration1=float(volumes[best]/total) if total else None,
                concentration10=float(np.sort(volumes)[-10:].sum()/total) if total else None,
                top_id=best if total else None,top_reach=int(counts[best]),
                max_reach=int(counts.max()),over_100=int((counts>100).sum()),
                links=len(links),direct_outside=float(w[(last>1)&~tied].sum()),
                not_linked=float(w[(last>1)&~seen&~tied].sum()),
                indirect_at_top=float(w[(last>1)&(a==best)].sum()),
                top_volume=float(volumes[best]))


def good_routes(rows,n,contacts,meetings,own,*,previous=None,save=False):
    """Analyze exactly one product. Never infer a chain by pooling disjoint products."""
    qty, length, codes = rows["qty"],rows["length"],rows["flags"]
    unknown = (codes&UNKNOWN)!=0
    long = ~unknown&((codes&LONG)!=0)
    loop = ~unknown&~long&((codes&RETURN)!=0)
    valid = ~(unknown|loop|long)
    masks = dict(unknown=unknown,unresolved_long=long,loop=loop,own_shelf=valid&(length==1),
                 direct=valid&(length==2),one=valid&(length==3),two=valid&(length==4),
                 three_plus=valid&(length>=5))
    if not np.all(np.sum(list(masks.values()),axis=0)==1):
        raise ValueError("Overlapping delivery classes")
    ok = valid&(length>=2)
    r = rows["route"][ok]
    w = qty[ok]
    length = length[ok]
    last = length.astype(int)-1
    paid = (codes[ok]&PAYMENT)!=0
    midpay = (rows["pay"][ok]&~np.uint16(1))!=0
    if np.any((length>r.shape[1]) | (rows["birth"][ok]>rows["tick"][ok])):
        raise ValueError("Unordered or truncated classification")
    answer = dict(total=float(qty.sum()+own),own=float(own),traced=float(w.sum()),**mass(masks,qty))
    answer["end_stock"] = float(w[(codes[ok]&DIRECT)==0].sum())
    answer["any_payment"] = float(w[paid].sum())
    answer["relay_payment"] = float(w[midpay].sum())
    answer["later_period"] = float(w[rows["birth"][ok]<rows["tick"][ok]].sum())
    answer["legs"] = float(w@last)
    answer["origin"] = origin_stats(r,last,w,contacts,meetings,n)
    mixed,split = batches(rows[ok],r,last,w,n)
    answer.update(mixed=float(w[mixed].sum()),split=float(w[split].sum()),
                  mixed_split=float(w[mixed&split].sum()),
                  mixed_split_no_payment=float(w[mixed&split&~paid].sum()))
    s = stages(r,length,w,n)
    s["w"] = w
    memory = {}
    if save:
        idx,pos = np.nonzero(np.arange(r.shape[1])[None,:]<last[:,None])
        edges = np.unique(r[idx,pos].astype(np.int64)*n+r[idx,pos+1])
    for key,threshold in CUTS.items():
        roles,flags = identify(r,length,s,threshold,n)
        result = dict(people={k:int(v.sum()) for k,v in roles.items()},**mass(flags,w),
                      **coincidence(last,paid,w,flags))
        examples = np.flatnonzero(flags["full"])
        if len(examples):
            j = examples[w[examples].argmax()]
            result["example"] = dict(path=r[j,:length[j]].tolist(),weight=float(w[j]),
                                     from_cycle=int(rows["birth"][ok][j]),
                                     to_cycle=int(rows["tick"][ok][j]),paid=int(rows["pay"][ok][j]))
        result["collector_mixed"] = float(w[flags["collector"]&mixed].sum())
        result["distributor_split"] = float(w[flags["distributor"]&split].sum())
        result["full_mixed_split"] = float(w[flags["full"]&mixed&split].sum())
        result["full_no_payment"] = float(w[flags["full"]&~paid].sum())
        result["full_no_relay_payment"] = float(w[flags["full"]&~midpay].sum())
        result["converge_no_payment"] = float(w[flags["converge_diverge"]&~paid].sum())
        if previous is not None:
            repeats,again = repeated(r,length,s,previous[key],roles,flags,n)
            result.update(recurring_people=repeats,**mass(again,w),
                          **mass(established(r,length,s,previous[key]),w))
        if save:
            memory[key] = dict(roles=roles,edges=edges)
        answer[key] = result
    return answer,memory
