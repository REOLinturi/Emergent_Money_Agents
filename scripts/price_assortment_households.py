"""Separate changes in aspirations from rationing and turnover, using saved accounts only."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.continue_price_network import schedule, verified_states
from scripts.price_assortment_summary import POLICIES, SEEDS, validate
from scripts.price_network_stats import compare, corr, distribution, ranks, tails

WINDOWS = ((101,500), (201,250), (401,500))
COLUMNS = ("living","target","fixed","income","production","output","assets","stock_units",
           "equal_units","spending","skill","retail","volume")
ABSENT = 1.e-10


def gaps(target, living):
    """Gini(L) = Gini(P)*mean(P)/mean(L) - C_P(P-L)/mean(L) + reranking."""
    target, living = np.asarray(target,float), np.asarray(living,float)
    if (target.shape != living.shape or target.ndim != 1 or len(target) < 2
            or np.any(living <= 0.) or np.any(target < living-ABSENT)):
        raise ValueError("Nonpositive, excess or unmatched household consumption")
    planned, realized = 2*ranks(target)-1, 2*ranks(living)-1
    total = living.sum()
    # Use a non-normalized shortfall term: the gaps can all be zero.
    a = planned @ target
    b = planned @ (target-living)
    c = (realized-planned) @ living
    gr = realized @ living/total
    if c < -1.e-12*total or abs((a-b+c)/total-gr) > 1.e-12:
        raise ArithmeticError("Invalid rank decomposition")
    return dict(living=float(gr), target=float(a/target.sum()),
                target_term=float(a/total), gap_term=float(-b/total),
                reorder_term=float(c/total), missing=float(1-total/target.sum()))


def transitions(prior, target, living):
    """Sum promotion/retreat rates by initial target, with fractional weights for ties."""
    prior, target, living = map(lambda x:np.asarray(x,float),(prior,target,living))
    if (prior.ndim!=1 or not prior.shape==target.shape==living.shape or np.min(prior)<=0
            or np.min(target)<=0 or not np.isfinite(target).all() or not np.isfinite(living).all()):
        raise ValueError("Unmatched consecutive targets")
    # Targets are observed baskets, not Rust branches. Very small targets can hit the base.
    ratio = target/prior
    bottom, top = tails(prior), tails(-prior)
    weights = np.array([np.ones_like(prior), bottom, 1-bottom-top, top])
    columns = dict(up=ratio>1.001,steady=(ratio>=.999)&(ratio<=1.001),trim=(ratio<.999)&(ratio>.8),
                   cut=ratio<=.8, log_change=np.log(ratio),
                   prior=prior,miss=living<.99*prior,deep=living<.8*prior)
    result = weights @ np.array(list(columns.values()),float).T/weights.sum(axis=1)[:,None]
    return {k:dict(zip(columns,map(float,row))) for k,row in
            zip(("all","bottom","middle","top"),result)}


def partners(links, n):
    ids = np.unique(np.concatenate(links))
    if ids.dtype.kind not in "iu" or np.any(ids<0) or np.any(ids>=n*n) or np.any(ids//n>=ids%n):
        raise ValueError("Unordered or invalid partner")
    return np.bincount(np.concatenate((ids//n,ids%n)).astype(np.int64),minlength=n)


def mean(rows):
    return {k:float(np.mean([d[k] for d in rows])) for k in rows[0]}


def exposure(ordered, block):
    r = ranks(ordered)
    lo, hi = tails(ordered), tails(-ordered)
    return {k:dict(low=float(lo @ x / lo.sum()), high=float(hi @ x / hi.sum()),
                   rank_corr=corr(r,ranks(x))) for k,x in block.items()}


def profiles(panel, background, steps):
    """Average individuals before ranking, keeping equal-sized person panels."""
    target,living = panel["target"],panel["living"]
    d,n = living.shape
    if (d<2 or n%10 or len(steps)!=d or
            any(v.shape!=(d,n) or not np.isfinite(v).all() for v in panel.values())):
        raise ValueError("Unbalanced accounts")
    people = {k:x.mean(axis=0,dtype=float) for k,x in panel.items()}
    daily = [gaps(p,l) for p,l in zip(target,living)]
    for i,rec in enumerate(steps):
        if not (abs(daily[i]["living"]-rec["living_standard_gini"]) < 1.e-8 and
                np.isclose(living[i].mean(),rec["living_standard_mean"],rtol=1.e-10,atol=1.e-10)
                and np.isclose(np.median(panel["fixed"][i]),rec["fixed_basket_living_standard_median"],
                               rtol=2.e-6,atol=2.e-6)):
            raise ValueError(f"Inconsistent daily living standard at offset {i}")
    moves = [transitions(t,u,l) for t,u,l in zip(target[:-1],target[1:],living[:-1])]
    movement = {k:mean([row[k] for row in moves]) for k in moves[0]}
    person = gaps(people["target"],people["living"])
    # Convexity of the Gini numerator. Daily Ginis must be weighted by actual consumption.
    weighted = float(np.average([m["living"] for m in daily],weights=living.sum(axis=1)))
    if weighted < person["living"]-1.e-10:
        raise ArithmeticError("Negative within-window turnover")
    balance = dict(day=mean(daily),person=person,weighted=weighted,turnover=weighted-person["living"],
                   short=float((living<.99*target).mean()),deep=float((living<.8*target).mean()),
                   persistent_short=float(((living<.99*target).mean(axis=0)>=.5).mean()),
                   any_deep=float((living<.8*target).any(axis=0).mean()))
    complete = {**people,**background}
    tail = {k:exposure(complete[k],complete) for k in ("living","target","contacts40","talent","order")}
    halves = {k:compare(*[p.mean(axis=0) for p in np.array_split(panel[k],2)])
              for k in ("living","fixed","target","income","assets","volume","production")}
    return dict(days=d,n=n,balances=balance,changes=movement,
                indicators={k:distribution(v) for k,v in complete.items()},
                relation=tail, halves=halves,
                by_turn=[{k:float(x[j:j+n//5].mean()) for k,x in people.items()}
                         for j in range(0,n,n//5)])


def read(path,m,seed,arm,ref):
    meta = json.loads((path/"trial.json").read_bytes())
    validate(meta,m,seed,arm,ref)
    info = verified_states(path,meta)
    if info["cycles"]!=500:
        raise ValueError("Partial data")
    n = 10_000
    windows = {}
    links = []
    data = {k:np.empty((400,n),dtype=np.float64) for k in COLUMNS}
    metrics = []
    prior = 0
    for end in schedule(0,500):
        with np.load(path/f"block_{end}.npz",allow_pickle=False) as block:
            if end<=40:
                links.append(block["edges"])
            if end==40:
                tal = block["talent"]
                if tal.shape!=(n,m) or not np.isin(tal,[0,1]).all():
                    raise ValueError("Invalid initial ability mask")
                background = dict(order=np.arange(n),talent=tal.sum(axis=1,dtype=float),
                                  contacts40=partners(links,n))
            if end>100:
                for k,tab in data.items():
                    v = block[k]
                    if v.shape!=(end-prior,n):
                        raise ValueError(f"Unmatched individuals in {k}")
                    tab[prior-100:end-100] = v
                rows = json.loads((path/f"rows_{end}.json").read_bytes())
                if [r["cycle"] for r in rows]!=list(range(prior+1,end+1)):
                    raise ValueError("Mismatched calendar")
                metrics.extend(r["metrics"] for r in rows)
            prior = end
    for first,last in WINDOWS:
        sl = slice(first-101,last-100)
        fields = {k:tab[sl] for k,tab in data.items()}
        windows[f"{first}-{last}"] = profiles(fields,background,metrics[sl])
    return dict(manifest=digest(path/"trial.json"),history=digest(path/"complete.json"),windows=windows)


def report(narrow,wide):
    history = json.loads((narrow/f"{SEEDS[0]}_{POLICIES[0]}"/"trial.json").read_bytes())
    ref = history["native"]
    pairs = {}
    for arm in POLICIES:
        for seed in SEEDS:
            case = pairs.setdefault(arm,{}).setdefault(str(seed),{})
            for folder,m in ((narrow,30),(wide,100)):
                case[str(m)] = read(folder/f"{seed}_{arm}",m,seed,arm,ref)
                print(arm,seed,m,"ok",flush=True)
    scripts = {name:digest(Path(__file__).with_name(name)) for name in
               (Path(__file__).name,"price_network_stats.py","continue_price_network.py",
                "price_network_accounts.py","price_assortment_summary.py")}
    return dict(native=ref,scripts=scripts,pairs=pairs)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,report(args.narrow,args.wide))
