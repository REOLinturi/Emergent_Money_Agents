"""Directional tests for crossed contact panels and previously observed counterparties.

These are offline measurements, not information provided to a simulated actor.
"""
import argparse
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_price_network import collect, covariates, FUTURES
from scripts.price_network_metrics import first_draws, tiegroups
from scripts.price_network_stats import ranks, tails, transform
from scripts.run_price_network import PAIRS, POLICIES, WINDOWS, cases

OUTCOMES = ("living","fixed","income","equal_units")
CHOICES = {
    "raw": (),
    "initial": ("innate","invitations"),
    "before": ("innate","invitations","early","contact40"),
    "previous": ("innate","invitations","previous","size","mix","bridging"),
}


def invitations(talent, seed):
    """Treat the same potential incoming counterpart as one distinct opportunity."""
    n = len(talent)
    raw = first_draws(seed,n,40).astype(np.int64)
    who = np.broadcast_to(np.arange(n), raw.shape)
    keep = raw != who
    recipients, actors = np.divmod(np.unique(raw[keep]*n + who[keep]),n)
    return proposed(talent, recipients, actors)


def proposed(talent, recipients, actors):
    n = len(talent)
    if (talent.ndim!=2 or not np.isin(talent,[0,1]).all() or actors.shape!=recipients.shape or
            np.any(actors==recipients) or len(np.unique(recipients*n + actors))!=len(actors) or
            not (np.all((actors>=0)&(actors<n)) and np.all((recipients>=0)&(recipients<n)))):
        raise ValueError("Invalid potential partners")
    count = np.bincount(recipients,minlength=n)
    palette = np.zeros_like(talent,dtype=float)
    np.add.at(palette,recipients,talent[actors])
    extra = (palette*(1.-talent)).sum(axis=1)
    return np.column_stack((count,extra/np.maximum(count,1)))


def degree(ids, n):
    a,b=np.divmod(ids,n)
    if np.any(a<0) or np.any(a>=b) or len(ids)!=len(np.unique(ids)):
        raise ValueError("Bad undirected relation")
    return np.bincount(a,minlength=n)+np.bincount(b,minlength=n)


def projection(values, outcome, weight):
    if (values.ndim!=2 or values.shape[0]!=len(outcome) or weight.shape!=outcome.shape or
            not np.isfinite(values).all() or not np.isfinite(outcome).all() or
            not np.isfinite(weight).all() or np.any(weight<0) or weight.sum()<=0):
        raise ValueError("Incomplete panel")
    root=np.sqrt(weight)
    matrix=np.column_stack((np.ones(len(outcome)),values))*root[:,None]
    return np.linalg.lstsq(matrix,outcome*root,rcond=1.e-9)[0]


def change(before, after, targets):
    delta = after-before
    if delta.ndim!=2 or delta.shape[1]!=2 or not np.isfinite(delta).all():
        raise ValueError("Mismatched opportunity panels")
    spread=delta.std(axis=0)
    if np.any(spread<=1.e-10):
        raise ValueError("Missing variation in opportunities")
    x = delta / [10.,spread[1]]
    full = np.linalg.matrix_rank(np.column_stack((np.ones(len(x)),x)))==3
    report = dict(sd=spread.tolist(),results={})
    weights=np.ones(len(x))
    for k,y in targets.items():
        raw=projection(x[:,:1],y,weights)
        joint=projection(x,y,weights)
        report["results"][k] = dict(per_ten=float(raw[1]),
                                     adjusted=float(joint[1]) if full else None,
                                     complement_sd=float(joint[2]) if full else None)
    return report


def directions(a,b):
    if a["talent"]!=b["talent"] or a["early"]==b["early"] or a["arm"]!=b["arm"]:
        raise ValueError("Only opportunities can vary")
    outcomes = {f"degree_{t}":b["degree"][t]-a["degree"][t] for t in (40,100)}
    for _,t in WINDOWS:
        for name in OUTCOMES:
            outcomes[f"{name}_{t}"]=100.*(ranks(b["later"][t][name])-ranks(a["later"][t][name]))
    return change(a["offered"],b["offered"],outcomes)


def lagged(case, s, edges, skill):
    """Use only the first 100 periods; no end-of-study selection or outcomes."""
    base,net = covariates(case,s,edges,skill)
    base["early"] = np.column_stack([ranks(s[40][k]) for k in
                        ("living","income","equal_units","production","skill","assets","retail")])
    at40 = [base[k][:,:base[k].shape[1]//2] for k in ("size","mix","bridging")]
    base["contact40"]=np.column_stack(at40)
    traits = {k: transform(v) for k,v in base.items() if k!="partners"}
    n=len(skill)
    paired=edges[100]
    out={}
    for k in ("living","income"):
        for end in ("top","bottom"):
            indicator=tails(-s[40][k] if end=="top" else s[40][k])
            share=tiegroups(n,*paired,indicator)
            # Do not interpret absence of trade as zero exposure among traders.
            weight=(1.-indicator)*(net["trades"]>0.)
            out[k+"_"+end]=(share,weight)
    return traits,out


def moments(controls, share, weights, response):
    """Last coefficient is the change in rank points for 10pp more trade with the group."""
    if (np.any((share<0)|(share>1)) or not np.isfinite(share).all() or
            weights.shape!=share.shape or response.shape!=weights.shape or
            not np.isfinite(weights).all() or np.any((weights<0)|(weights>1)) or weights.sum()==0):
        raise ValueError("Invalid trader shares")
    w = weights/weights.sum()
    xs=np.column_stack((np.ones(len(share)),controls,10.*share))
    if not np.isfinite(xs).all() or not np.isfinite(response).all():
        raise ValueError("Nonfinite regression data")
    return xs.T @ (w[:,None]*xs), xs.T @ (w*response), float(response@(w*response))


def solve(stats):
    a,b,_=stats
    coef=np.linalg.lstsq(a,b,rcond=1.e-9)[0]
    reduced=np.linalg.lstsq(a[:-1,:-1],b[:-1],rcond=1.e-9)[0]
    projection=np.linalg.lstsq(a[:-1,:-1],a[:-1,-1],rcond=1.e-9)[0]
    identified=a[-1,-1]-a[-1,:-1]@projection>1.e-8
    return coef if identified else None,np.r_[reduced,0.]


def evaluate(train, test):
    coef,reduced=solve(train)
    local,_=solve(test)
    a,b,c=test
    def loss(beta):
        return max(0.,float(c-2.*b@beta+beta@a@beta))
    mse=loss(reduced)
    # Compare predictive loss on held-out persons with and without exposure.
    gain=mse-loss(coef) if coef is not None else None
    return dict(train_slope=None if coef is None else float(coef[-1]),
                observed_slope=None if local is None else float(local[-1]),
                baseline_mse=mse,mse_reduction=gain,
                relative_gain=gain/mse if mse>1.e-9 and gain is not None else None)


def holdout(inputs):
    ids=set(pair for pair,_ in inputs)
    if len(ids)<2:
        raise ValueError("Need distinct groups")
    out={}
    for excluded in sorted(ids):
        train=[v for (u,_),v in inputs.items() if u!=excluded]
        state=tuple(sum(z) for z in zip(*train))
        for (u,name),v in inputs.items():
            if u==excluded:
                out[name]=dict(omitted=excluded,**evaluate(state,v))
    if len(out)!=len(inputs):
        raise ValueError("Repeated economy name")
    return out


def run(root):
    files=("price_network_direction.py","analyze_price_network.py","price_network_metrics.py",
           "price_network_stats.py","run_price_network.py","price_network_accounts.py")
    report=dict(method={k:digest(Path(__file__).with_name(k)) for k in files},groups={},
                checks={},peers={},coverage={})
    for arm in POLICIES:
        models={}
        for pair in PAIRS:
            tab=[]
            for case in cases([pair],[arm]):
                print(case.name,flush=True)
                s,edges,_,skill,checks=collect(root/case.name,case,False)
                report["checks"][case.name]=checks
                traits,peers=lagged(case,s,edges,skill)
                tab.append(dict(talent=case.talent,early=case.early,arm=arm,later=s,skill=skill,
                                offered=invitations(skill,case.early),
                                degree={t:degree(edges[t][0],len(skill)) for t in (40,100)}))
                coverage={}
                for who,(share,weights) in peers.items():
                    key=who.split("_")[0]
                    coverage[who]=dict(eligible=float(weights.sum()),
                        exposed=float(weights@(share>0)/weights.sum()),
                        share=float(weights@share/weights.sum()))
                    for level,variables in CHOICES.items():
                        x=np.column_stack([traits[v] for v in variables]) if variables else np.zeros((len(skill),0))
                        for _,t in FUTURES:
                            model=f"{arm}_{t}_{who}_{level}"
                            block=models.setdefault(model,{})
                            block[pair[0],case.name]=moments(x,share,weights,100.*ranks(s[t][key]))
                report["coverage"][case.name]=coverage
            for i,j in ((0,1),(2,3)):
                np.testing.assert_array_equal(tab[i]["skill"],tab[j]["skill"])
                report["groups"][f'{arm}_{pair[0]}_{tab[i]["talent"]}']=directions(tab[i],tab[j])
        for k,records in models.items():
            report["peers"][k]=holdout(records)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/price_network"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,run(args.root))
