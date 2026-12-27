"""Audit 500 matched cycles of the existing 30-good trials at 3k and 10k.

These are two sizes of different populations, not the same people followed
from a small to a large market. There is no intervention in the simulation.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_price_continuation import join
from scripts.analyze_price_trials import aggregate, evaluate, load_series
from scripts.continue_price_network import schedule
from scripts.price_breadth import trial
from scripts.price_household_panel import read_panel
from scripts.price_network_stats import distribution
from scripts.run_price_network import POLICIES
from scripts.run_price_trials import configuration
from scripts.run_stock_comparison import stock_config

PERIODS=((1,100),(101,500),(301,400),(401,500))
SEEDS=(2129,2131)
INDICATORS=("living_standard_mean","living_standard_median","living_standard_p10",
            "living_standard_gini","fixed_basket_living_standard_median","average_efficiency",
            "rare_pay","rare_paid","rare_diverse_share","diverse_if_rare","diverse_if_other",
            "rare_goods_monetary_share","rare_goods_exchange_media_share",
            "value_weighted_rare_goods_monetary_share")


def audit_loss(row):
    x,y=row["x_net"],row["y_net"]
    tx,ty=row["tx"],row["ty"]
    a,b,c,d=[row[k] for k in ("bid_x","ask_y","bid_y","ask_x")]
    if not min(x,y,a,b,c,d,tx,ty)>0. or max(tx,ty)>1. or row["actor"]==row["peer"]:
        raise ValueError("Invalid bid, quantity or partner")
    left=np.float32(c)/np.float32(d)*np.float32(tx)
    right=np.float32(b)/(np.float32(a)*np.float32(ty))
    score=float(left-right)
    exact=c/d*tx-b/(a*ty)
    g1=a*x-b*y/ty
    g2=c*y-d*x/tx
    if not np.allclose([g1,g2],[row["gain_a"],row["gain_b"]],rtol=1.e-10,atol=1.e-9):
        raise ValueError("Different realized surplus")
    if min(g1,g2)>=0 or score!=row["score32"] or exact!=row["score64"]:
        raise ValueError("Conflicting exception trace")
    # The score is in X/Y. Settlement averages the two reciprocal quotes (Y/X).
    boundaries = d/(c*tx),a*ty/b
    err=abs(y/x-.5*sum(boundaries))
    if err>1.e-12*max(1.,y/x) or not np.isclose(y/x,row["rate"],rtol=1.e-13,atol=0.):
        raise ValueError("Unexpected settlement midpoint")
    return dict(**row,sign_change=bool(score>0 and exact<0),ulp=float(np.spacing(left)),
                half_slack_error=err,lower_y_per_x=boundaries[0],upper_y_per_x=boundaries[1])


def interval(data,metrics,pay,n,i,j):
    q=slice(i-1,j)
    fields=aggregate(metrics,pay,i,j)
    response={k:fields[k] for k in INDICATORS}
    output=metrics["production_time_value"][q].sum()
    living=data["mean"][q]
    fixed=data["fixed"][q]
    if min(fixed.min(), living.min()) < .99 or output<=0.:
        raise ValueError("Missing subsistence or gross output")
    response.update(
        per_capita_trades=float(pay["trades"][q].mean()/n),
        real_units=float(metrics["production_total"][q].mean()/n),
        trade_units=float(metrics["accepted_trade_volume"][q].mean()/n),
        tce=float(metrics["tce_cost_in_time_total"][q].sum()/output),
        spoil=float(metrics["spoilage_cost_in_time_total"][q].sum()/output),
        missed=float((data["shortfall"][q]>.01).mean()),
        deep=float((data["shortfall"][q]>.2).mean()),
        person_mean=distribution(living.mean(axis=0))["median"],
        person_median=float(np.median(np.median(living,axis=0))),
        person_log=float(np.median(np.exp(np.log(living).mean(axis=0)))))
    return response


def check_pair(left,right,seed,policy):
    if left["binary"]!=right["native"] or right["start"]!=0 or right["end"]!=500:
        raise ValueError("Wrong binary or period")
    small,big=(dict(d["config"]) for d in (left,right))
    if (small.pop("population")!=3000 or big.pop("population")!=10000 or small!=big or
            small["active_acquaintances"]!=100 or small["acquaintances"]!=100 or
            small["goods"]!=30 or small["seed"]!=seed or
            stock_config(left["config"])!=asdict(configuration(seed,policy))):
        raise ValueError("Factors other than population changed")


def measure(folder, n, seed, policy):
    path=folder/f"{seed}_{policy}"
    if n==3000:
        ref=evaluate(folder,seed,policy,False)
        marker=path/"verified.json"
        verified=json.loads(marker.read_bytes())
        panel=read_panel(path,verified["outcomes"],500,n)
        metrics,pay=(load_series(path/(t+".jsonl"),500) for t in ("metrics","prices"))
        if int(pay["trades"].sum())!=ref["trades"]:
            raise ValueError("Missing small-population settlements")
    else:
        marker=path/"complete.json"
        panel,metrics,pay,_,_,start,end=join(path)
        if (start,end)!=(0,500):
            raise ValueError("Wrong period")
    np.testing.assert_array_equal(metrics["accepted_trade_count"],pay["trades"])
    np.testing.assert_allclose(metrics["living_standard_mean"],panel["mean"].mean(axis=1),rtol=3.e-6)
    measures={f"{i}-{j}":interval(panel,metrics,pay,n,i,j) for i,j in PERIODS}
    phases={}
    for width in (5,10,20):
        for off in (0,width//2):
            events=trial(panel,metrics,width=width,offset=off)
            phases[f"{width}_{off}"]=dict(counts=events["counts"],worst=(events["worst"] or {}).get("drop"))
    report=dict(summary=measures,phases=phases,negative=int(pay["negative"].sum()),
                max_loss=float(pay["loss_max"].max()),settled=int(pay["trades"].sum()),
                meta=digest(marker),settings=digest(path/"trial.json"))
    if n==10000:
        exceptions=[]
        for i in schedule(0,500):
            for row in json.loads((path/f"rows_{i}.json").read_bytes()):
                exceptions.extend(dict(cycle=row["cycle"],**audit_loss(v)) for v in row["exceptions"])
        if len(exceptions)!=report["negative"]:
            raise ValueError("Incomplete exception audit")
        report["exceptions"]=exceptions
    return report


def run(small,big):
    trials={}
    binary=set()
    for arm in POLICIES:
        trials[arm]={}
        for seed in SEEDS:
            x,y=[json.loads((d/f"{seed}_{arm}"/"trial.json").read_bytes()) for d in (small,big)]
            check_pair(x,y,seed,arm)
            binary.add(x["binary"])
            left,right=measure(small,3000,seed,arm),measure(big,10000,seed,arm)
            diff={}
            for t,lo in left["summary"].items():
                hi=right["summary"][t]
                diff[t]={k:hi[k]-v if v is not None and hi[k] is not None else None for k,v in lo.items()}
            trials[arm][str(seed)]=dict(small=left,large=right,large_minus_small=diff)
            print(arm,seed,"paired cycles",flush=True)
    if len(binary)!=1:
        raise ValueError("Inconsistent build")
    return dict(pairs=trials,script=digest(Path(__file__)),binary=next(iter(binary)))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--small",type=Path,required=True)
    args.add_argument("--large",type=Path,required=True)
    args.add_argument("--out",type=Path,required=True)
    p=args.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(p.out,run(p.small,p.large))
