"""Evaluate the predeclared clock intervention. Each independent seed gets one vote."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.price_clock import SCENARIOS, PANELS, END, PAIRS, POLICIES, cases, method, offset
from scripts.price_network_stats import distribution, ranks
from scripts.price_network_summary import across, same_keys

PERIODS=((1,1),(2,10),(11,40),(1,40),(41,41),(42,50),(51,100),(41,100),
         (101,200),(201,300),(301,400),(401,401),(402,402),(402,410),(411,450),
         (451,500),(401,500))
REFERENCE="control"


def effects(values):
    """Fixed id contrast: D = old first half minus old second half.
    First three entries reconstruct the three nonconstant terms of the 2x2.
    """
    same_keys(values,SCENARIOS)
    c,e,l,s=[values[k] for k in ("control","beginning","later","shifted")]
    return dict(initial=(c+l-e-s)/4, subsequent=(c+e-l-s)/4, joint=(c-e-l+s)/4,
                permanent=(c-s)/2, mature=(c-values["mature"])/2,
                pulse=(c-values["pulse"])/2, net=(values["pulse"]-values["mature"])/2,
                constant=(c+e+l+s)/4)


def difference(x):
    if x.ndim!=1 or not len(x) or len(x)%2 or not np.isfinite(x).all():
        raise ValueError("Unbalanced halves")
    n=len(x)//2
    return float(np.mean(x[:n])-np.mean(x[n:]))


def inspect_parts(parts):
    same_keys(parts,SCENARIOS)
    ledger={}
    for name,rows in parts.items():
        first=1
        for row in rows:
            if row["first"]!=first or row["last"]<first or row["last"]>END or row["worst"]>1.:
                raise ValueError("Invalid history")
            if name==REFERENCE and row["changed"]:
                raise ValueError("The simulation does not reproduce the control")
            key=row["file"]
            if key in ledger and ledger[key]!=row:
                raise ValueError("Inconsistent shared history")
            ledger[key]=row
            first=row["last"]+1
        if first!=END+1:
            raise ValueError("Short history")
    history={name:b"" for name in parts}
    for t in range(1,END+1):
        # Sharing a file is valid iff the entire schedule up to t was the same.
        histories={}
        inverse={}
        for name,rows in parts.items():
            history[name]+=bytes([offset(name,2,t)])
            shape=history[name]
            filename=next(row["file"] for row in rows if row["first"]<=t<=row["last"])
            if histories.setdefault(shape,filename)!=filename or inverse.setdefault(filename,shape)!=shape:
                raise ValueError("Wrong grouping of common prefixes")
    return dict(steps=sum(row["last"]+1-row["first"] for row in ledger.values()),
                trades=sum(row["trades"] for row in ledger.values()),
                control=sum(row["trades"] for row in parts[REFERENCE]),
                max_fraction=max(row["worst"] for row in ledger.values()))


def read(folder,case,root,audit):
    done=json.loads((folder/"complete.json").read_bytes())
    proof=done["inputs"]
    if (proof!=json.loads((folder/"manifest.json").read_bytes()) or proof["method"]!=method()
            or proof["case"]!=vars(case) or proof["audit"]!=digest(audit)
            or proof["native"]!=json.loads(audit.read_bytes())["native"]
            or proof["reference"]!=digest(root/case.name/"complete.json")):
        raise ValueError("Different source or participant")
    parts=done["parts"]
    info=inspect_parts(parts)
    info.update(marker=digest(folder/"complete.json"),control_manifest=proof["reference"])
    for row in {row["file"]:row for rows in parts.values() for row in rows}.values():
        if digest(folder/row["file"])!=row["sha"]:
            raise ValueError("Unverified clock panel")
    return parts,info


def panels(folder,rows,n):
    series={k:[] for k in PANELS}
    for r in rows:
        with np.load(folder/r["file"]) as a:
            same_keys(a.files,PANELS)
            for k,seq in series.items():
                x=a[k]
                if (x.shape!=(r["last"]-r["first"]+1,n) or not np.isfinite(x).all()
                        or k not in ("income","equal_units") and np.any(x<0)):
                    raise ValueError("Invalid historical series")
                seq.append(x)
            if int(series["active"][-1].sum())!=r["trades"]:
                raise ValueError("Trade ledger disagrees with panel")
    result={k:np.concatenate(seq) for k,seq in series.items()}
    for k,j in (("volume",result["active"]+result["passive"]),("passive",result["pre"]+result["post"])):
        np.testing.assert_array_equal(result[k],j)
    np.testing.assert_array_equal(result["active"].sum(axis=1),result["passive"].sum(axis=1))
    return result


def observe(x,y):
    # Compare ranks of the personal means, not averages of daily ranks.
    pos=ranks(x)
    report=dict(gap=100*difference(pos),gap_units=difference(x),mean=float(x.mean()),
                mae_rank=100*float(np.abs(ranks(y)-pos).mean()),mean_change=float(x.mean()-y.mean()))
    return report


def populations(folder,case,parts):
    base={}
    measured={}
    for name in SCENARIOS:
        data=panels(folder,parts[name],case.config(1).population)
        for start,end in PERIODS:
            key=f"{start}_{end}"
            values={k:x[start-1:end].mean(axis=0,dtype=float) for k,x in data.items()}
            if name==REFERENCE:
                base[key]=values
            stats={}
            for k,x in values.items():
                stats[k]=observe(x,base[key][k])
                if k in ("living","fixed"):
                    stats[k].update(distribution(x))
                    stats[k]["gap_log"]=100*difference(np.log(x))
            measured.setdefault(key,{})[name]=stats
        del data
    return measured


def summarize(group):
    same_keys(group,[pair[0] for pair in PAIRS])
    results={}
    for start,end in PERIODS:
        key=f"{start}_{end}"
        view={i:g[key] for i,g in group.items()}
        def agg(f):
            return across({s:[f(x)] for s,x in view.items()})
        window={}
        for k in PANELS:
            effects_by={}
            stats=("gap","gap_units","mean","mae_rank","mean_change")
            if k in ("living","fixed"):
                stats+=("median","p10","p90","gini","top","gap_log")
            for z in stats:
                effects_by[z]=dict(values={a:agg(lambda x:x[a][k][z]) for a in SCENARIOS})
                if z.startswith("gap"):
                    comparisons={s:effects({a:t[a][k][z] for a in SCENARIOS}) for s,t in view.items()}
                    effects_by[z]["effects"]={a:across({s:[v[a]] for s,v in comparisons.items()})
                                               for a in next(iter(comparisons.values()))}
            window[k]=effects_by
        results[key]=window
    return results


def run(root,source,audit):
    result=dict(audit=digest(audit),script=digest(Path(__file__)),files=method(),checks={},policies={})
    result["files"].update({f:digest(Path(__file__).with_name(f))
                             for f in ("price_network_summary.py","price_network_stats.py")})
    for arm in POLICIES:
        histories={}
        for case in cases(PAIRS,[arm])[::4]:
            print(case.name,flush=True)
            folder=root/case.name
            parts,checks=read(folder,case,source,audit)
            result["checks"][case.name]=checks
            histories[case.talent]=populations(folder,case,parts)
        result["policies"][arm]=summarize(histories)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--source",type=Path,default=Path("runs/price_network"))
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,run(args.root,args.source,args.audit))
