"""Receipt-side diagnostics for collection before wholesale, for one product at a time."""
import numpy as np

from scripts.price_chain_events import PAYMENT
from scripts.price_chain_routes import diversity, mass


def delivery_costs(rows):
    """Allocate costs only to the share delivered; never multiply the truckload by its buyers."""
    count = rows["length"].astype(int)-1
    w = rows["qty"]
    keep = rows["retained"]
    if (np.any((count<1)|(count>11)) or not np.isfinite(keep).all() or
            np.any((keep<=0)|(keep>1.)) or np.any(rows["first"]==0)):
        raise ValueError("Invalid origin transfer factors")
    result = {}
    for key,sel in (("direct",count==1),("one",count==2),("two",count==3),("long",count>=4)):
        result[key] = dict(net=float(w[sel].sum()),source=float((w[sel]/keep[sel]).sum()))
    return result


def handling(rows, merged):
    """Volumes refer to terminal use. Size comparison uses corresponding full trades only."""
    first = rows["first"]
    sale = rows["second"]
    before = rows["first_net"]
    after = rows["second_gross"]
    ratio = rows["second_yield"]
    if (np.any((first==0)|(first>=sale)) or np.any((before<=0)|(after<=0)) or
            np.any((ratio<=0)|(ratio>1.)) or
            not all(np.isfinite(v).all() for v in (before,after,ratio))):
        raise ValueError("Invalid assembly chronology or transfer")
    out = {}
    for label,flag in (("pooled",merged),("other",~merged)):
        weight = rows["qty"][flag]
        ix = sale[flag]
        kinds,firsts = np.unique(ix,return_index=True)
        a,b = before[flag],after[flag]
        # An incoming delivery can split across many outgoing ones. Keep slots, not sums
        # of those full loads. Averages below weight by quantities reaching final use.
        out[label] = dict(net=float(weight.sum()),larger=float(weight[b>a*(1+1.e-9)].sum()),
             first=float(weight@a),second=float(weight@b),opportunities=len(kinds),
             firsts=len(np.unique(first[flag])),cost_sum=float(weight@(1.-ratio[flag])),
             load_sum=float(b[firsts].sum()),load_net=float((b*ratio[flag])[firsts].sum()),
             origin=float((weight/rows["retained"][flag]).sum()))
    return out


def availability(paths, n, opening):
    """Compare ex post origins in opening lists with receipts and physical relays.

    All weights are units surviving to final outside consumption. The opening
    network is frozen before the warm-up. No quote, willingness or causal effect
    is inferred from this opportunity proxy.
    """
    length = paths["length"]
    r = paths["route"]
    w = paths["qty"]
    if np.any(length<2) or opening.shape[0]!=n:
        raise ValueError("Invalid reachability sample")
    supply = np.bincount(r[:,0],weights=w,minlength=n)
    if (opening>=n).any():
        raise ValueError("Contact out of bounds")
    # opening is deduplicated and padded with -1; do not map it to person zero.
    supply = np.append(supply,0.)
    local = supply[opening]
    distinct = np.count_nonzero(local,axis=1)
    local_eff = local.sum(axis=1)**2/np.maximum((local*local).sum(axis=1),1.e-300)
    out = dict(origins=int(np.count_nonzero(supply)),people=n,
               slots=int((opening>=0).sum()),opportunity=int((distinct>=3).sum()),
               opportunity_eff=int((local_eff>=3.-1.e-10).sum()))
    for label,lim in (("arrived",2),("sent",3),("forward",4)):
        via = length>=lim
        receiver,origin = r[via,1].astype(int),r[via,0].astype(int)
        amount = w[via]
        pairs = np.unique(receiver.astype(np.int64)*n+origin)
        count = np.bincount(pairs//n,minlength=n)
        effective = diversity(receiver,origin,amount,n)
        out[label] = dict(any=int((count>0).sum()),three=int((count>=3).sum()),
                          effective=int((effective>=3.-1.e-10).sum()),
                          available=int(((distinct>=3)&(count>=3)).sum()),
                          weight=float(amount.sum()),
                          three_weight=float(amount[count[receiver]>=3].sum()),
                          eff_weight=float(amount[effective[receiver]>=3.-1.e-10].sum()))
    return out


def opening_links(friends):
    ids = np.asarray(friends,dtype=np.int64)
    if ids.ndim!=2 or ids.shape[1]<1 or np.any(ids>=len(ids)):
        raise ValueError("Invalid contact ids")
    ids = np.sort(np.where((ids<0)|(ids==np.arange(len(ids))[:,None]),-1,ids),axis=1)
    ids[:,1:][ids[:,1:]==ids[:,:-1]] = -1
    return ids


def farm_routes(rows, n, collectors, merged, split, sources=3., minimum=2.):
    """Only acyclic, known routes with at least two intermediaries are eligible here.

    Distinguish an assembly stage from a wholesale operation that buys directly
    from producers. Require actual downstream merchants for the latter.
    The second node may also deliver straight to a final consumer.
    """
    r = rows["route"]
    last = rows["length"].astype(int)-1
    w = rows["qty"]
    paid = (rows["flags"]&PAYMENT)!=0
    if np.any(last<3) or np.any(last>=r.shape[1]):
        raise ValueError("Expected complete onward deliveries")
    origin,first,second,third = r[:,:4].T
    collector = collectors[first]
    upstream = diversity(first,origin,w,n)
    downstream = diversity(first,second,w,n)
    direct = (upstream>=sources-1.e-10)&(downstream>=minimum-1.e-10)
    many_sources = diversity(second,first,w,n)>=minimum-1.e-10
    many_customers = diversity(second,third,w,n)>=minimum-1.e-10
    # More demanding criterion: two effective collectors actually supply this
    # destination and at least two effective further intermediaries receive.
    onward = last>=4
    inputs = diversity(second[onward],first[onward],w[onward],n)>=minimum-1.e-10
    farms = diversity(second[collector],first[collector],w[collector],n)>=minimum-1.e-10
    stores = diversity(second[onward],third[onward],w[onward],n)>=minimum-1.e-10
    direct_wholesale = direct[first]
    # A wholesale operator may take farm deliveries in person and also accept
    # shipments from independent collectors. Count a supplier identity only once.
    hub = np.concatenate((first,second[onward]))
    weight = np.concatenate((w,w[onward]))
    suppliers = np.concatenate((origin,first[onward]))
    customers = np.concatenate((second,third[onward]))
    handles = ((diversity(hub,suppliers,weight,n)>=minimum-1.e-10)&
               (diversity(hub,customers,weight,n)>=minimum-1.e-10))
    own = np.bincount(first,weights=w,minlength=n)
    via = np.bincount(second[onward&collector],weights=w[onward&collector],minlength=n)
    dual = (np.minimum(own,via)>=.1*np.bincount(hub,weights=weight,minlength=n))&handles
    dual_in = dual[first]
    dual_via = collector&onward&dual[second]
    combined_out = collector&(many_sources&many_customers)[second]
    distinct = collector&onward&(farms&stores)[second]
    into_wholesale = collector&onward&(inputs&stores)[second]
    # Alternative stringent definition: the same set of lots supports both ends.
    sub = collector & onward
    both = (diversity(second[sub],first[sub],w[sub],n)>=minimum-1.e-10)&(
            diversity(second[sub],third[sub],w[sub],n)>=minimum-1.e-10)
    joint = sub&both[second]
    masks = dict(farm_hub=direct_wholesale, farm_hub_mixed=direct_wholesale&merged,
                 farm_hub_split=direct_wholesale&split, farm_hub_batch=direct_wholesale&merged&split,
                 farm_hub_no_pay=direct_wholesale&~paid,
                 collector_hub=combined_out, collector_hub_retail=combined_out&~onward,
                 collector_hub_onward=combined_out&onward, collector_trade=distinct,
                 collector_wholesale=into_wholesale,
                 collector_wholesale_batch=into_wholesale&merged,
                 collector_wholesale_no_pay=into_wholesale&~paid,
                 dual_source=dual_in|dual_via,dual_direct=dual_in,dual_via=dual_via,
                 collector_trade_joint=joint,collector_trade_batch=joint&merged,
                 collector_trade_no_pay=joint&~paid,
                 farm_any=joint|direct_wholesale, farm_overlap=joint&direct_wholesale)
    # The two masks are not mutually exclusive and the stricter supplier set
    # need not have the same concentration as the full set.
    return masks


def collection_detail(rows,n,collectors,merged,split,sources=3.,minimum=2.):
    result = farm_routes(rows,n,collectors,merged,split,sources,minimum)
    out = mass(result,rows["qty"])
    # A concrete case illustrates the topology; it is not the unit of inference.
    for field in ("collector_trade_joint","collector_wholesale","farm_hub_batch","collector_hub"):
        pos = np.flatnonzero(result[field])
        if len(pos):
            j = pos[np.argmax(rows["qty"][pos])]
            z = rows[j]
            out[field+"_example"] = dict(path=z["route"][:z["length"]].tolist(),
                birth=int(z["birth"]),use=int(z["tick"]),net=float(z["qty"]),
                pay=int(z["pay"]),batch=bool(merged[j]),divided=bool(split[j]))
    return out
