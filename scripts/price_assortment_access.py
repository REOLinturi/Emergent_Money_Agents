"""Local contact opportunities vs random complete contact lists. No counterfactual trades."""
import argparse
import csv
from functools import lru_cache
import json
from math import comb
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from emergent_money.state import ROLE_PRODUCER, ROLE_CONSUMER, ROLE_RETAILER
from scripts.acceptance_history import digest
from scripts.price_assortment_delivery import SEEDS, RULES, POLICIES, history
from scripts.price_assortment_summary import categories, ratio
from scripts.price_network_stats import tails

KINDS = ("producers","makers","merchants","both","any")
STATES = (300,450,500)
SCOPES = ("all","top","bottom")


@lru_cache(maxsize=8192)
def random_contacts(n,sources,k,threshold):
    """Mean over egos, no self-links. Each subset has n-k possible egos."""
    if not 0 <= sources <= n or not 1 <= k < n or not 1 <= threshold <= n:
        raise ValueError("Invalid sample without replacement")
    # Average of draws from n-1 (sources or sources-1) is a uniform k-set of n.
    # Subtract exact counts before dividing to avoid cancellation for rare goods.
    total = comb(n,k)
    miss = sum(comb(sources,j)*comb(n-sources,k-j) for j in range(min(k+1,threshold)))
    return (total-miss)/total


def pools(stock, base, extra, level, roles):
    """Opening offer gate, not a quote or a forecast for the rest of the day."""
    if (stock.ndim!=2 or roles.shape!=stock.shape or base.shape!=stock.shape
            or extra.shape!=(stock.shape[1],) or level.shape!=(len(stock),)
            or stock.dtype!=np.float64 or any(v.dtype!=np.float32 for v in (base,extra,level))
            or not np.isin(roles,[ROLE_PRODUCER,ROLE_RETAILER,ROLE_CONSUMER]).all()
            or any(not np.isfinite(v).all() for v in (stock,base,extra,level))
            or np.min(stock)<0 or np.min(base)<=0 or np.min(level)<1. or np.min(extra)<0.):
        raise ValueError("Invalid shelf snapshot or roles")
    need = base + np.maximum(level[:,None]-np.float32(1.),np.float32(0))*extra
    spare = stock > (need+np.float32(1.)).astype(float)
    makers = roles==ROLE_PRODUCER
    merchants = roles==ROLE_RETAILER
    return dict(producers=makers, makers=makers&spare, merchants=merchants&spare,
                both=(makers|merchants)&spare, any=spare)


def network(friends):
    if (friends.ndim!=2 or friends.dtype.kind not in "iu" or not 1<=friends.shape[1]<len(friends)
            or np.min(friends)<0 or np.max(friends)>=len(friends)
            or (friends==np.arange(len(friends))[:,None]).any()
            or (np.diff(np.sort(friends,axis=1),axis=1)==0).any()):
        raise ValueError("Incomplete or non-simple directed network")
    return friends


def coverage(names, friends, living):
    """Use a person's outbound contacts only, holding counts and supplies fixed."""
    friends = network(friends)
    n,k = friends.shape
    m = names["producers"].shape[1]
    if (set(names)!=set(KINDS) or living.shape!=(n,) or not np.isfinite(living).all()
            or any(mask.shape!=(n,m) or mask.dtype!=np.bool_ for mask in names.values())):
        raise ValueError("Unmatched market")
    contacts = {key:np.zeros((n,m),dtype=np.int32) for key in KINDS}
    for key,mask in names.items():
        dest = contacts[key]
        for i in range(0,n,256):
            dest[i:i+256] = np.sum(mask[friends[i:i+256]],axis=1,dtype=np.int32)
    if (np.any(contacts["producers"]<contacts["makers"])
            or np.any(contacts["both"]!=contacts["makers"]+contacts["merchants"])
            or np.any(contacts["both"]>contacts["any"])):
        raise ValueError("Non-nested supplier categories")
    products = []
    for key,mask in names.items():
        for j,sources in enumerate(mask.sum(axis=0).tolist()):
            z = contacts[key][:,j]
            no = z==0
            products.append(dict(kind=key,good=j,count=sources,mean=float(z.mean()),
                                 expected=sources*k/n,
                                 random1=random_contacts(n,sources,k,1),
                                 random3=random_contacts(n,sources,k,3),
                                 one=float((z>=1).mean()),three=float((z>=3).mean()),
                                 own_only=float((no & mask[:,j]).mean()),
                                 empty=float((no & ~mask[:,j]).mean())))
    results = []
    for group,weight in zip(SCOPES,(np.ones(n), tails(-living), tails(living)),strict=True):
        norm = weight / weight.sum()
        def avg(x):
            return float(norm @ x)
        for key,z in contacts.items():
            missing = z==0
            deficit = missing.sum(axis=1)
            union = (missing & ~names[key]).sum(axis=1)
            results.append(dict(kind=key, group=group, missing=avg(deficit),
                                complete=avg(deficit==0),missing_self=avg(union),complete_self=avg(union==0),
                                singles=avg((z==1).sum(axis=1)),three=avg((z>=3).sum(axis=1)),
                                trader_only=avg(((contacts["makers"]==0)&(contacts["merchants"]>0)).sum(axis=1))))
    return products, results


def snapshot(folder,tick,n,m,info):
    file = folder/f"state_{tick}"/"checkpoint_latest.npz"
    block = folder/f"block_{tick}.npz"
    if (digest(file)!=info["archives"][file.parent.name]["npz"]
            or digest(block)!=info["blocks"][str(tick)][block.name]):
        raise ValueError("Changed contact ledger")
    with np.load(file,allow_pickle=False) as z, np.load(block,allow_pickle=False) as values:
        friends = z["state__friend_id"]
        masks = pools(*(z["state__"+key] for key in
                        ("stock","base_need","market__elastic_need","needs_level","role")))
        actual = values["living"][-1]
    if friends.shape!=(n,100) or masks["any"].shape!=(n,m):
        raise ValueError("Only 100 fully active contacts")
    counts,rows = coverage(masks,friends,actual)
    return dict(period=tick,checkpoint=digest(file),contacts=rows,products=counts)


def with_origins(channels,n,k):
    rows = []
    for g,p in enumerate(channels):
        x = p["local"]
        origins = x["origins"]
        if (x["people"]!=n or x["slots"]!=n*k or not 0<origins<=n
                or not 0<=x["opportunity_eff"]<=x["opportunity"]<=n):
            raise ValueError("Check opening contact list or origins")
        result = dict(good=g,origins=origins,random=random_contacts(n,origins,k,3),
                      opportunity=x["opportunity"]/n,opportunity_eff=x["opportunity_eff"]/n)
        previous = n
        for stage in ("arrived","sent","forward"):
            r = x[stage]
            if (not 0<=r["effective"]<=r["three"]<=r["any"]<=n or r["three"]>previous
                    or not max(0,r["three"]+x["opportunity"]-n) <= r["available"] <= min(r["three"],x["opportunity"])):
                raise ValueError("Unmatched number of sources")
            previous = r["three"]
            for field in ("three","effective","available"):
                result[stage+"_"+field] = r[field]/n
        rows.append(result)
    return rows


def stages(channels,equal):
    """Loss on the surviving shipment's source-equivalent amounts (no spoilage)."""
    out = {}
    for kind in ("direct","one","two","long","pooled","other"):
        entries = [p["costs"][kind] for p in channels]
        def rates(field, numerator, denominator, complement=False):
            a = np.array([v[numerator] for v in entries],float)
            b = np.array([v[denominator] for v in entries],float)
            if (not np.isfinite(a+b).all() or np.any(a<0.) or np.any(b<0.)
                    or np.any(a>b*(1.+1.e-10))):
                raise ValueError("Invalid material or load cost")
            use = b>0.
            val = None
            if use.any():
                val = float((a[use]/b[use]).mean()) if equal else float(a.sum()/b.sum())
                if complement:
                    val = 1.-val
            out[field+"_"+kind] = val
        out["products_"+kind] = int(sum(v["net"]>0 for v in entries))
        if kind in ("pooled","other"):
            rates("tce","net","origin",True)
            rates("larger","larger","net")
            rates("tce_second","cost_sum","net")
            rates("tce_load","load_net","load_sum",True)
        else:
            rates("tce","net","source",True)
    return out


def matching(panels,old):
    for record in panels:
        if record["group"] not in old:
            continue
        check = old[record["group"]]
        for field,y in record.items():
            if field not in check or field=="group":
                continue
            if y is None or check[field] is None:
                if y!=check[field]:
                    raise ValueError("Unobserved TCE set to zero")
            else:
                np.testing.assert_allclose(y,check[field],rtol=1.e-9,atol=2.e-12)


def analyze(root,small,wide,archives):
    src = root/"price_assortment_summary.json"
    d = json.loads(src.read_bytes())
    proofs = {src.name:digest(src)}
    if any(digest(Path(__file__).with_name(k))!=v for k,v in d["methods"].items()):
        raise ValueError("Changed contact baseline")
    if archives:
        prior = root/"price_distribution.json"
        route = root/"price_assortment_delivery.json"
        old = json.loads(prior.read_bytes())
        delivery = json.loads(route.read_bytes())
        if (delivery["macro"]!=proofs[src.name] or delivery["control"]!=digest(prior)
                or any(digest(Path(f))!=h for f,h in delivery["inputs"].items())):
            raise ValueError("Different delivery analysis")
        proofs.update({p.name:digest(p) for p in (prior,route)})
    collection = {}
    panels = []
    for arm in RULES:
        for seed in SEEDS:
            case = collection.setdefault(arm,{}).setdefault(str(seed),{})
            for folder,m in ((small,30),(wide,100)):
                base = folder/f"{seed}_{arm}"
                header = base/"complete.json"
                if digest(header)!=d["pairs"][arm][str(seed)][str(m)]["meta"]:
                    raise ValueError("Different completion record")
                info = json.loads(header.read_bytes())
                row = case[str(m)] = dict(states=[snapshot(base,k,10000,m,info) for k in STATES])
                if not archives:
                    continue
                rec,_,files = history(d,base,root/"price_assortment_routes",root,seed,arm,m)
                if any(delivery["inputs"][path]!=code for path,code in files.items()):
                    raise ValueError("Mismatched ledger")
                for book in POLICIES:
                    orig = rec["channels"][book]
                    seen = row[book] = with_origins(orig,10000,100)
                    groups = []
                    for group,cols in categories(m).items():
                        p = {name:float(np.mean([seen[j][name] for j in cols])) for name in seen[0] if name!="good"}
                        p["forward_given"] = ratio(p["forward_available"],p["opportunity"])
                        p["forward_outside"] = ratio(p["forward_three"]-p["forward_available"],1.-p["opportunity"])
                        costs = {}
                        for label in ("units","equal"):
                            rates = stages([orig[g] for g in cols],label=="equal")
                            panels.append(dict(goods=m,arm=arm,seed=seed,book=book,group=group,weight=label,**p,**rates))
                            if label=="units":
                                costs = rates
                        groups.append(dict(group=group,**p,**costs))
                    if m==30:
                        reference = {r["group"]:r for r in old["detail"] if r["population"]==10000
                                     and r["policy"]==arm and r["seed"]==seed and r["order"]==book
                                     and r["sample"]==451 and r["end"]==500}
                        matching(groups,reference)
                print(seed,arm,m,"contact opportunities and route costs checked",flush=True)
    scripts = {f:digest(Path(__file__).with_name(f)) for f in (Path(__file__).name,
               "price_assortment_delivery.py","price_network_stats.py","price_collection.py")}
    return dict(inputs=proofs,sources=scripts,pairs=collection,delivery=panels)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--snapshots-only",action="store_true")
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        data = analyze(args.results,args.narrow,args.wide,not args.snapshots_only)
        if data["delivery"]:
            with args.out.with_suffix(".csv").open("w",encoding="utf-8",newline="") as output:
                writer = csv.DictWriter(output,fieldnames=data["delivery"][0].keys(),lineterminator="\n")
                writer.writeheader()
                writer.writerows(data["delivery"])
        _atomic_write_json(args.out.with_suffix(".json"),data)
