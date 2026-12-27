"""Descriptive reach of private address choices, never an agent lookup.

For a fixed snapshot use A -> B iff A chose B. Distances are paths of
possible invitations, not directed amounts of a barter transaction. A
relationship can be useful for goods moving in either direction, and a
path alone does not establish that any goods moved along it.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab import resident, network
from scripts.parallel_lab.budget import read


def frame(folder, expected):
    info=json.loads((folder/"manifest.json").read_bytes())
    path=folder/"body.bin"
    if (info["manifest_sha256"]!=resident.fingerprint(info) or info["sha256"]!=expected or
            path.stat().st_size!=info["bytes"] or digest(path)!=expected):
        raise ValueError("Invalid address snapshot")
    n=info["config"]["population"]
    k=info["config"]["acquaintances"]
    if not 100<n<=100000 or k!=100:
        raise ValueError("Unexpected address frame")
    off=0
    for name,shape,dt in info["schema"]:
        if name=="links":
            if shape!=[n,k] or dt!="<i4" or off+4*n*k>info["base_bytes"]:
                raise ValueError("Unrecognised address shape")
            with path.open("rb") as f:
                ids=np.fromfile(f,np.int32,count=n*k,offset=off).reshape(n,k)
            resident.validate_links(ids)
            if np.any(ids<0):
                raise ValueError("Reach after the lists have filled only")
            return ids,info
        off+=int(np.prod(shape,dtype=np.int64))*np.dtype(dt).itemsize
    raise ValueError("Missing address frame")


def quantiles(x):
    return dict(mean=float(np.mean(x)),min=int(np.min(x)),max=int(np.max(x)),
                quantiles=np.quantile(x,[.01,.1,.5,.9,.99]).tolist())


def two(links):
    """Deduplicate actual invitations with and without one intermediary.

    Destinations are sorted per origin, so parallel routes count only once.
    With a single index vector and one row of length K*(K+1) temporary
    storage, this works without ever creating an N by N distance array.
    """
    if np.any(links<0):
        raise ValueError("Requires full address books")
    n,k=links.shape
    out=np.zeros(n,np.int32)
    inc=np.zeros(n,np.int32)
    for i,adj in enumerate(links):
        dest=np.unique(np.r_[adj,links[adj].ravel()])
        dest=dest[dest!=i]
        out[i]=len(dest)
        inc[dest]+=1
    if out.sum()!=inc.sum() or out.max()>min(n-1,k*(k+1)):
        raise ValueError("Unbalanced directed reach")
    return out,inc


def invitation_distances(links, origins, depth):
    n=len(links)
    rows=[]
    for person in origins:
        seen=np.zeros(n,bool)
        seen[person]=True
        current=np.array([person],np.int32)
        row=[]
        for _ in range(depth):
            if current.size:
                adj=links[current].ravel()
                current=np.unique(adj[~seen[adj]])
                seen[current]=True
                if seen.all():
                    current=np.empty(0,np.int32)
            row.append(int(seen.sum())-1)
        rows.append(row)
    return np.array(rows,dtype=np.int64)


def inspect(links,seed,number):
    n,k=links.shape
    graph=network.graph_stats(links)
    out,inc=two(links)
    origins=np.random.default_rng(seed).choice(n,size=min(n,number),replace=False)
    depth=invitation_distances(links,origins,4)
    if not np.all(depth[:,0]==k) or not np.array_equal(depth[:,1],out[origins]):
        raise AssertionError("Directed paths disagree")
    return dict(network=graph,outgoing=quantiles(out),incoming=quantiles(inc),
                share_2=float(out.mean()/(n-1)),
                sampled_count=len(origins), sample_by_step=[quantiles(x) for x in depth.T],
                share_by_step=(depth.mean(0)/(n-1)).tolist(),
                sample_all_in_3=int((depth[:,2]==n-1).sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--long",required=True,type=Path)
    parser.add_argument("--sample",type=int,default=128)
    parser.add_argument("--seed",type=int,default=2417)
    args=parser.parse_args()
    if args.out.exists() or not 1<=args.sample<=1024 or args.seed<0:
        parser.error("Use a new report and verify sampling")
    _worker_setup(8)
    deps={}
    source=read(args.long,deps)
    p=source["panels"][0]
    by_day={s["cycle"]:s for s in p["samples"]}
    doc=dict(scope=__doc__,deps=deps,script=digest(Path(__file__)),seed=args.seed,
             priority=priority(),samples=[], requested=args.sample)
    with AwakeGuard():
        for item in p["archives"]:
            root=Path(source["path"])/f'gpu_{item["day"]:07d}'
            links,info=frame(root,item["sha256"])
            row=inspect(links,args.seed,args.sample)
            if not all(v==by_day[item["day"]][k] for k,v in row["network"].items()):
                raise ValueError("Not the saved graph")
            row.update(day=info["cycle"],source=info["sha256"])
            doc["samples"].append(row)
            _atomic_write_json(args.out,doc)
            print(row["day"],row["share_2"],row["incoming"]["max"],row["sample_all_in_3"],flush=True)
    doc["complete"]=True
    _atomic_write_json(args.out,doc)


if __name__=="__main__":
    main()
