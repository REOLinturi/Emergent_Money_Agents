"""Dispatch position, trading outcomes and later living standards.

Groups are formed before the dispatch lottery. 'Early' and 'late' mean
within the same group, not globally in the day. Descriptive paired
contrasts, not an independence test on trades. A fixed dispatch order,
its randomised serial version, and concurrent runs measure different
things. Only serial randomisation assigns the service rank itself.
"""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.consumption_metrics import actual_basket
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab.phenomena import ARMS, sample
from scripts.parallel_lab.screen import set_variant
from scripts.parallel_lab.workers import state_id
from scripts.price_search_continuity import health

COLS=("deals","attempts","stale","living","fixed","stock_value","rare_stock","degree","lead_fraction")
ALLOWED=[k for k in ARMS if k.startswith(("deskready","deskdraw","deskwalk","deskfixed"))]


def validate(table):
    """Check that the jobs launched for every group form a permutation."""
    n=len(table)
    start,rank,width,dispatch,ticket,posted,attempts,deals,stale,worker=table.T
    i=np.arange(n)
    if (not n or table.shape!=(n,10) or (start<0).any() or (start>i).any() or
            (width<1).any() or (width>64).any() or np.any((i-start)>=64)
            or (dispatch<0).any() or (dispatch>=width).any() or (rank<0).any() or (rank>=width).any()
            or np.any(start[start]!=start) or np.any(rank[start]!=0) or np.any(width[start]!=width)
            or np.any(posted[start]!=posted) or np.any(posted<0) or np.any(attempts<deals)
            or np.any(deals<0) or np.any(worker<0) or np.any(stale<0)
            or np.any((ticket<0)!=(deals==0)) or np.any(ticket>=posted)):
        raise ValueError("Invalid group accounting")
    order=np.argsort(start,kind="stable")
    expected=np.bincount(start,minlength=n)
    if not np.array_equal(expected[start],width):
        raise ValueError("Incomplete group")
    predicted=i-(np.cumsum(expected)-expected)[start[order]]
    if not np.array_equal(rank[order],predicted) or not np.array_equal(
            np.sort(start*64+dispatch),np.sort(start*64+rank)):
        raise ValueError("Nonunique rank")
    # Odd middle positions are neutral. Integer weights sum to zero in
    # every group, without any fitting to the outcomes.
    return np.sign(width-1-2*dispatch).astype(np.int8)


def measures(e, snap):
    table=np.asarray(e._desk_seats).reshape(-1,10)
    signs=validate(table)
    if table[:,7].sum()!=snap.accepted_trade_count or table[:,6].sum()!=snap.proposed_trade_count:
        raise ValueError("Turn counts different from market totals")
    s=e.state
    _, consumed=actual_basket(s,e.backend,e.config)
    b=s.base_need.astype(float)
    value=s.stock*s.market.average_price.astype(float)
    total=value.sum(axis=1)
    rare=np.divide(value[:,:25].sum(axis=1),total,out=np.zeros_like(total),where=total>0.)
    out=np.column_stack((table[:,7],table[:,6],table[:,8],
                         consumed.sum(axis=1)/b.sum(axis=1),np.min(consumed/b,axis=1),
                         total,rare,(s.friend_id>=0).sum(axis=1),
                         np.divide(table[:,4],table[:,5],out=np.full(len(table),np.nan),
                                   where=table[:,4]>=0)))
    if not np.isfinite(out[:,:-1]).all() or np.min(out[:,:-1])<0.:
        raise ValueError("Nonphysical row")
    return table, signs, out


def corr(x,y):
    if len(x)<2 or np.std(x)==0 or np.std(y)==0:
        return None
    return float(np.corrcoef(x,y)[0,1])


def position_matrix(x):
    w=(x!=0).sum(axis=0)
    return np.divide(x.sum(axis=0),w,out=np.zeros(x.shape[1]),where=w>0)


def summary(signs,obs):
    """With a time lag k the last k starts are ineligible in both arms."""
    if (signs.ndim!=2 or len(signs)<2 or not np.isin(signs,[-1,0,1]).all()
            or np.any(signs.sum(axis=1)!=0) or obs.shape!=(*signs.shape,len(COLS))):
        raise ValueError("Need equal-sized matched samples")
    half=len(signs)//2
    exposure=(signs!=0).sum(axis=0)
    enough=exposure>=max(2,len(signs)//4)
    freq=position_matrix(signs)[enough]
    w=exposure[enough]
    if not len(freq):
        raise ValueError("No repeatedly eligible owners")
    early,late=signs>0,signs<0
    f=position_matrix(signs[:half])[enough]
    l=position_matrix(signs[half:])[enough]
    ordinal=np.linspace(-1.,1.,signs.shape[1])[enough]
    result=dict(eligible=int(len(freq)),pair_count=int(early.sum()),turns=int(signs.size),
                fraction=float(early.mean()+late.mean()),split_half=corr(f,l),
                by_id=corr(freq,ordinal),imbalance=float(np.mean(freq*freq)),
                random_scale=float(np.mean(1./w)),persistent_advantage=int((freq>.5).sum()),
                persistent_disadvantage=int((freq<-.5).sum()),
                first_decile=float(position_matrix(signs)[:max(1,signs.shape[1]//10)].mean()),
                last_decile=float(position_matrix(signs)[-max(1,signs.shape[1]//10):].mean()),
                contrasts={},early_exposure_later_mean={})
    for j,key in enumerate(COLS[:-1]):
        result["early_exposure_later_mean"][key]=corr(f,obs[half:,:,j].mean(axis=0)[enough])
    # Negative lag is a placebo measuring pre-existing differences.
    for lag in (-1,0,1,5,20):
        if len(signs)<=abs(lag):
            continue
        a=slice(max(-lag,0),len(signs)-max(lag,0))
        b=slice(max(lag,0),len(signs)-max(-lag,0))
        res={}
        for j,key in enumerate(COLS):
            y=obs[b,:,j]
            x=y[early[a]]
            z=y[late[a]]
            if key=="lead_fraction":
                # Actual receipt timing is undefined without a trade; report
                # denominators separately and do not call this sample paired.
                x,z=x[np.isfinite(x)],z[np.isfinite(z)]
            if not len(x) or not len(z):
                continue
            res[key]=dict(n_early=len(x),n_late=len(z),early=float(x.mean()),late=float(z.mean()),
                          difference=float(x.mean()-z.mean()),
                          proportion=float(x.mean()/z.mean()-1.) if z.mean() else None)
        result["contrasts"][str(lag)]=res
    return result


def launch(name,e,args):
    set_variant(ARMS[name])
    os.environ["EM_LAB_SEATS"]="1"
    n=e.config.population
    if not (e.config.goods==e.config.acquaintances==e.config.active_acquaintances==
            e.config.demand_candidates==e.config.supply_candidates==100):
        raise ValueError("Only full 100/100")
    observed=np.empty((args.steps,n,len(COLS)),dtype=np.float64)
    slots=np.empty((args.steps,n),dtype=np.int8)
    audits=[]
    account=hashlib.sha256()
    start=e.cycle
    for i in range(-args.burn,args.steps):
        if i in (0,args.steps-1) or i>0 and (i+1)%args.audit==0:
            snap,proof=sample(e,args.workers)
            audits.append(proof)
        else:
            snap=e.step()
        if not check_live(e) or e._native_basket_execution["rayon_workers"]!=args.workers:
            raise ValueError("Fallback or wrong worker count")
        health(e)
        if i<0:
            continue
        table,seat,row=measures(e,snap)
        if name.startswith("deskfixed") and not np.array_equal(table[:,1],table[:,3]):
            raise ValueError("Fixed reference changed queue order")
        if ("+draw" in ARMS[name])!=e._desk_draw:
            raise ValueError("Bad order")
        if "deskserial" in ARMS[name] and e._parallel_counter[4]!=n:
            raise ValueError("Serial reference not serial")
        slots[i]=seat
        observed[i]=row
        account.update(table.tobytes())
        account.update(row.tobytes())
        if (i+1)%50==0:
            print(e.config.seed,name,i+1,flush=True)
    stats=summary(slots,observed)
    print(e.config.seed,name,"split half",stats["split_half"],"imbal.",stats["imbalance"],"random",
          stats["random_scale"],"current trades",stats["contrasts"]["0"]["deals"]["difference"],flush=True)
    return dict(arm=name,initial=start,seed=e.config.seed,population=n,final=e.cycle,
                state=state_id(e,_metrics_payload(snap,e)),proof=account.hexdigest(),audits=audits,result=stats)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",choices=ALLOWED,required=True)
    parser.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    parser.add_argument("--seeds",nargs="*",type=int,default=[])
    parser.add_argument("--burn",type=int,default=0)
    parser.add_argument("--population",type=int,default=1000)
    parser.add_argument("--audit",type=int,default=25)
    parser.add_argument("--workers",type=int,default=8,choices=(1,2,4,8))
    parser.add_argument("--steps",type=int,required=True)
    args=parser.parse_args()
    if (args.out.exists() or bool(args.seeds)==bool(args.checkpoints) or not 101<=args.population<=10000
            or args.steps<2 or args.burn<0 or args.audit<1 or len(set(args.arms))!=len(args.arms)):
        parser.error("Use a fresh destination and valid paired sources")
    _worker_setup(args.workers)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    data=dict(scope=__doc__,script=digest(Path(__file__)),binary=digest(native_binary_path()),
              workers=args.workers,priority=priority(),burn=args.burn,steps=args.steps,rows=[])
    with AwakeGuard():
        for i,key in enumerate(args.checkpoints or args.seeds):
            shift=i%len(args.arms)
            for name in args.arms[shift:]+args.arms[:shift]:
                e=(load_checkpoint(key) if args.checkpoints else
                   SimulationEngine.create(scaled_config(key,"retail",args.population,100,100)))
                result=launch(name,e,args)
                del e
                data["rows"].append(dict(result,source=digest(key/"checkpoint_latest.npz") if args.checkpoints else str(key)))
                _atomic_write_json(args.out,data)


if __name__=="__main__":
    main()
