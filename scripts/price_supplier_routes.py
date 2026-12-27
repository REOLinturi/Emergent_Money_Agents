"""Follow the new stock output of previously small and large suppliers.

This observer uses the physical ledger of an unaltered serial replay. The
training period (451-475) and outcome period (476-500) never share parcels.
"""
import argparse
import csv
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.observe_price_chains import replay
from scripts.price_chain_events import EVENT, LONG, MADE, PAYMENT, RETURN, UNKNOWN
from scripts.price_chain_indices import RULES
from scripts.price_chain_repeats import classify
from scripts.price_chain_routes import CUTS, diversity
from scripts.price_distribution_report import GROUPS

CLASSES = ("inactive", "small", "middle", "large")
ROLES = ("farm_hub", "collector_wholesale")
CODES = (2129, 2131)
START, MID, END = 451, 475, 500


def weights(previous):
    """Fractional membership across active suppliers; zeroes form a separate stratum."""
    if previous.ndim != 1 or not np.isfinite(previous).all() or np.any(previous < 0.):
        raise ValueError("Invalid production")
    used = previous > 0.
    m = int(used.sum())
    shares = {"inactive": (~used).astype(float)}
    _, ids, counts = np.unique(previous[used], return_inverse=True, return_counts=True)
    lo = counts.cumsum()-counts
    for name, a, b in (("small", 0., .5), ("middle", .5, .9), ("large", .9, 1.)):
        mass = np.maximum(0., np.minimum(lo+counts, b*m)-np.maximum(lo, a*m))
        shares[name] = np.zeros(len(previous))
        shares[name][used] = (mass/counts)[ids]
        if not np.isclose(shares[name].sum(), (b-a)*m, rtol=1.e-10, atol=1.e-8):
            raise ValueError("Invalid cohort size")
    np.testing.assert_allclose(sum(shares.values()), 1., atol=1.e-13)
    return shares


def production(archive, n, m, start=START, mid=MID, end=END):
    """Only MADE events create new units on the shelf; exclude prior stock and receipts."""
    archive.flush()
    archive.seek(0)
    magic, pop, goods, first, cutoff, stop = struct.unpack("<4s5I", archive.read(24))
    if (magic, pop, goods, cutoff, stop) != (b"DCH2", n, m, start, end) or first>start:
        raise ValueError("Incompatible production trace")
    made = np.zeros((2, n, m))
    for k in range(first, end+1):
        tick, count = struct.unpack("<II", archive.read(8))
        if tick != k:
            raise ValueError("Incorrect ledger timing")
        if tick<start:
            archive.seek(count*EVENT.itemsize+8*n*m, 1)
            continue
        events = np.frombuffer(archive.read(count*EVENT.itemsize), dtype=EVENT, count=count)
        add = events[events["kind"]==MADE]
        if (np.any(add["source"]!=add["target"]) or np.any(add["gross"]!=add["net"]) or
                np.any(add["net"]<=0.) or not np.isfinite(add["net"]).all()):
            raise ValueError("Invalid production")
        np.add.at(made[int(tick>mid)], (add["source"],add["good"]), add["net"])
        if len(archive.read(8*n*m))!=8*n*m:
            raise ValueError("Partial stock record")
    if archive.read(1):
        raise ValueError("Unexpected trailing events")
    return made


def delivery(rows, made, mid=MID, end=END):
    """Match producers to acyclic external deliveries on one good."""
    n = made.shape[1]
    if (made.shape!=(2,n) or np.any(made<0.) or not np.isfinite(made).all() or
            np.any(rows["tick"]>end) or np.any(rows["birth"]>rows["tick"]) or
            len(np.unique(rows["good"]))>1):
        raise ValueError("Invalid producer or shipment panel")
    known = ((rows["flags"]&(UNKNOWN|RETURN|LONG))==0)&(rows["birth"]>mid)
    parts = rows[known]
    length = parts["length"].astype(int)
    if (np.any(length<1) or np.any(length>parts["route"].shape[1]) or
            np.any(parts["qty"]<=0.) or not np.isfinite(parts["qty"]).all()):
        raise ValueError("Invalid traced lot")
    first = parts["route"][:,0]
    amount = parts["qty"]
    if (first>=n).any():
        raise ValueError("Invalid source")

    def volumes(mask):
        return np.bincount(first[mask], weights=amount[mask], minlength=n).astype(float)

    own, direct, one, onward = (volumes(mask) for mask in
                               (length==1, length==2, length==3, length>=4))
    external = direct+one+onward
    unallocated = made[1]-own-external
    if np.any(unallocated < -1.e-6-made[1]*1.e-9) or np.any((made[1]==0.) & (external>0.)):
        raise ValueError("Delivered more units than produced")
    via = length>=4
    relay = parts[via]
    src, dst, next_hop = relay["route"][:,:3].T
    q = relay["qty"]
    incoming, leaving = diversity(dst,src,q,n), diversity(dst,next_hop,q,n)
    stages, pooled = classify(relay,n,CUTS["strict"])
    spec = (incoming+1.e-10>=3.)&(incoming+1.e-10>=2.*leaving)
    roles = dict(assembly=spec[dst], pooled=pooled, **{k:stages[k] for k in ROLES})
    delivered = {k:np.bincount(src[m],weights=q[m],minlength=n).astype(float)
                 for k,m in roles.items()}
    # Keep the original route classification and denominator. Only remove
    # parcels observed as the counter-leg of an immediate consumption trade.
    plain = (parts["flags"] & PAYMENT) == 0
    for prefix, selected in (("no_pay_", plain), ("marked_", ~plain)):
        delivered[prefix+"traced"] = volumes(selected & (length >= 2))
        for name, mask in (("direct", length == 2), ("one", length == 3), ("onward", via)):
            delivered[prefix+name] = volumes(selected & mask)
        for name, mask in roles.items():
            kept = mask & selected[via]
            delivered[prefix+name] = np.bincount(
                src[kept], weights=q[kept], minlength=n).astype(float)
    if np.any(delivered["collector_wholesale"]>delivered["assembly"]+1.e-6):
        raise ValueError("Unidentified collector")
    sold = length==2
    eff = diversity(first[sold], parts["route"][sold,1], amount[sold], n)
    repeated = eff >= 3.-1.e-10
    dimensions = dict(people=np.ones(n), active=(made[1]>0.), outside=(external>0.),
                      direct_only=(direct>0.)&((one+onward)==0.),
                      indirect_only=(direct==0.)&(external>0.), multiple=repeated,
                      both=(direct>0.)&((one+onward)>0.), direct_users=(direct>0.),
                      previous=made[0], production=made[1], own=own, traced=external, direct=direct,
                      one=one, onward=onward, direct_multiple=direct*repeated,
                      unallocated=unallocated, **delivered)
    strata = weights(made[0])
    strata["all"] = np.ones(n)
    return {k:{name:float(member@x) for name,x in dimensions.items()}
            for k,member in strata.items()}


def validate(part, ref):
    """Traced outcomes must reconstruct the independent 200-cycle opening."""
    all_goods = part["all"]
    np.testing.assert_allclose(all_goods["traced"], ref["late"], rtol=2.e-9, atol=1.e-6)
    for k in ROLES:
        np.testing.assert_allclose(all_goods[k], ref["strict"][k]["late"], rtol=2.e-9, atol=1.e-6)
    for key,v in all_goods.items():
        np.testing.assert_allclose(sum(part[g][key] for g in CLASSES), v, rtol=1.e-9, atol=1.e-6)


class Observer:
    def __init__(self, archive, reference):
        self.archive = archive
        self.reference = reference
        self.groups = {}

    def before(self, ids):
        self.n = len(ids)

    def stratify(self, panels, network, cutoff):
        if cutoff!=MID or len(panels["living"])!=END-START+1:
            raise ValueError("Invalid study window")
        self.output = production(self.archive,self.n,30)

    def consume(self, label, rows, totals, contacts, meetings, reference):
        half = MID-START+1
        for i, block in enumerate((slice(None,half),slice(half,None))):
            np.testing.assert_allclose(self.output[i].sum(axis=0),
                                       totals["production"][block].sum(axis=0), rtol=1.e-9)
        self.groups[label] = []
        order = np.argsort(rows["good"], kind="stable")
        borders = np.searchsorted(rows["good"],np.arange(31),sorter=order)
        for g in range(30):
            current = rows[order[borders[g]:borders[g+1]]]
            details = delivery(current, self.output[:,:,g])
            validate(details, self.reference[label][g]["repeat"])
            self.groups[label].append(details)


def replay_producers(channel, dest, tmp, full=False):
    ref = json.loads(channel.read_bytes())
    folder = Path(ref["source"])
    n, m, contacts = ref["dimensions"]
    if (n not in (3000,10000) or (m,contacts)!=(30,100) or
            (ref["start"], ref["begin"],ref["end"])!=(300,START,END) or
            ref["native"]!=digest(native_binary_path()) or
            ref["checkpoint"]!=digest(folder/"state_300"/"checkpoint_latest.npz")):
        raise ValueError(f"Unmatched long replay {channel}")
    control = channel.parent.with_name(channel.parent.name.replace("price_channels_","price_chains_"))/channel.name
    if control==channel or digest(control)!=ref["reference"]:
        raise ValueError("Missing or changed long replay")
    start = 450 if not full and (folder/"state_450"/"checkpoint_latest.npz").exists() else 300
    exe = tmp/"price_chain.exe"
    ident = f"{n}_{folder.name}"
    marker = dest/(ident+".json")
    sources = json.loads(control.read_bytes())
    checks = {**sources["scripts"],**ref["scripts"]}
    if (any(digest(Path(__file__).with_name(k))!=v for k,v in checks.items()) or
            digest(exe)!=sources["ledger"] or sources["source"]!=folder.as_posix()):
        raise ValueError("Comparing incompatible versions")
    sig = dict(script=digest(Path(__file__)),channel=digest(channel),
               start=start,initial=digest(folder/f"state_{start}"/"checkpoint_latest.npz"))
    if marker.is_file():
        result = json.loads(marker.read_bytes())
        if result["identifier"]!=sig:
            raise ValueError(f"Refusing to overwrite {marker}")
    else:
        with tempfile.TemporaryFile(dir=tmp) as archive:
            watch = Observer(archive,ref)
            report = replay(exe,folder,start,450-start,50,tmp,observer=watch)
        if (report["matched_cycles"]!=500-start or report["checkpoint"]!=sig["initial"] or
                report.get("end_state")!="matched" or report["dimensions"]!=ref["dimensions"]):
            raise ValueError(f"Incomplete replay of {ident}")
        if start==300 and report["verification"]!=sources["verification"]:
            raise ValueError(f"Different decisions at {ident}")
        result = dict(identifier=sig,cycles=report["matched_cycles"],decisions=report["verification"],
                      trades=report["settled"],results=watch.groups)
        _atomic_write_json(marker,result)
    print(ident, result["cycles"], result["trades"], "verified", flush=True)
    seed, arm = folder.name.split("_",maxsplit=1)
    return dict(population=n,policy=arm,seed=int(seed)), result


def group_rates(goods):
    """Pool numerators and denominators, but give each good one vote in the parallel view."""
    outcomes = dict(active_rate=("active","people"), delivered_rate=("outside","people"),
                    among_active=("outside","active"), direct_clients=("multiple","outside"),
                    only_direct=("direct_only","outside"), only_relays=("indirect_only","outside"),
                    both_routes=("both","outside"), own_share=("own","production"),
                    traced_share=("traced","production"))
    for name in ("direct","direct_multiple","one","onward","assembly","pooled",*ROLES):
        outcomes[name+"_share"] = name,"traced"
    for name in ("traced","direct","one","onward","assembly","pooled",*ROLES):
        outcomes["no_pay_"+name+"_share"] = "no_pay_"+name,"traced"
        outcomes["marked_among_"+name] = "marked_"+name,name
        for good in goods:
            if not np.isclose(good["marked_"+name] + good["no_pay_"+name], good[name],
                              rtol=2.e-9, atol=1.e-6):
                raise ValueError(f"Unbalanced payment marks: {name}")
    pooled = {k:sum(r[k] for r in goods) for k in goods[0]}
    for key,(a,b) in outcomes.items():
        rates = [x[a]/x[b] for x in goods if x[b]>0]
        if rates and (max(rates)>1.+1.e-6 or min(rates)<0):
            raise ValueError(f"Invalid rate for {key}")
        pooled[key] = pooled[a]/pooled[b] if pooled[b] else None
        pooled[key+"_equal"] = float(np.mean(rates)) if rates else None
        pooled[key+"_defined"] = len(rates)
    return pooled


def rows_for(key, result):
    for book in ("fifo","lifo"):
        source = result["results"][book]
        for group,(lo,hi) in GROUPS.items():
            for cohort in (*CLASSES,"all"):
                goods = [p[cohort] for p in source[lo:hi]]
                yield dict(**key,order=book,group=group,cohort=cohort,**group_rates(goods))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channels",nargs="+",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--full",action="store_true",help="Require warm-up from 300 on both scales")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    _worker_setup(8)
    rows=[]
    seen=set()
    with AwakeGuard():
        for channel in args.channels:
            files=sorted(channel.glob("*_300_150_50.json"))
            if not files:
                raise ValueError(f"Empty evidence at {channel}")
            for f in files:
                key,result=replay_producers(f,args.out,args.tmp,args.full)
                item=(key["population"],key["policy"],key["seed"])
                if item in seen or key["policy"] not in RULES or key["seed"] not in CODES:
                    raise ValueError("Duplicate or unknown producer evidence")
                seen.add(item)
                rows.extend(rows_for(key,result))
    file=args.out.with_suffix(".csv")
    with file.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "cohort cells", digest(file))


if __name__=="__main__":
    main()
