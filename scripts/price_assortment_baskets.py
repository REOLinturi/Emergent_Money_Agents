"""Decompose the fixed-basket score using the common *additional* basket already chosen.

For each date the normalised pattern of desired extras can be recovered from
the product totals. Person-level measurements remain independent of this
reconstruction; four stored states per trajectory anchor it to actual decisions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.continue_price_network import verified_states, schedule
from scripts.price_assortment_summary import validate, POLICIES, SEEDS

WINDOWS = ((101,200), (201,300), (301,400), (401,500), (101,500))
ANCHORS = (150,300,450,500)
RTOL = 1.e-6


def decomposition(base, demand, target, living, fixed):
    """Use the person's planned volume, not their realised volume, to construct F*."""
    base, demand, target, living, fixed = (np.asarray(x,float) for x in
                                         (base,demand,target,living,fixed))
    if (base.ndim != 1 or target.ndim != 1 or base.shape != demand.shape
            or not target.size or living.shape != target.shape or fixed.shape != target.shape
            or not all(np.isfinite(v).all() for v in (base,demand,target,living,fixed))
            or np.any(base<=0) or np.any(target < 1.) or np.any(demand < target.size*base)
            or np.any(living > target + 1.e-9) or np.any(fixed < 1.-1.e-4)
            or np.any(fixed > living + RTOL*living)):
        raise ValueError("Inconsistent basic, desired or achieved consumption")
    np.testing.assert_allclose(demand.sum(), base.sum()*target.sum(), rtol=2.e-11)
    extras = demand - target.size*base
    if not extras.sum():
        raise ValueError("No above-baseline demand, so the extra basket is unidentified")
    composition = extras / extras.sum()
    intensity = composition / (base/base.sum())
    factor = intensity.min()
    filled = 1. + factor*(target-1.)
    if np.any(fixed > filled + RTOL*filled):
        raise ValueError("An attained minimum exceeds a fully supplied basket")
    x, p, q, y = map(float,map(np.median,(target,filled,fixed,living)))
    # Paired averages, and separately the difference between medians. A person
    # at the median in one series need not be the same person in the next.
    return dict(plan=x, living=y, full=p, fixed=q, volume_gap=x-y, difference=x-q,
                mix=x-p, unfilled=p-q, mean_mix=float(np.mean(target-filled)),
                mean_unfilled=float(np.mean(filled-fixed)), mean_missing=float(np.mean(target-living)),
                over_1pct=float(np.mean(fixed<.99*filled)), over_20pct=float(np.mean(fixed<.8*filled)),
                factor=float(factor), low=int(np.argmin(intensity)), high=int(np.argmax(intensity)),
                max_factor=float(intensity.max()), first_eight=float(composition[:8].sum()),
                max_share=float(composition.max()), effective=float(1./(composition@composition)),
                along_base=float(np.minimum(composition,base/base.sum()).sum())), filled, composition


def anchor(path, status, tick, base, full, comp, goal, living, fixed, threshold):
    """Verify plan, denominator and shortfall against non-aggregated checkpoint values."""
    source = path/f"state_{tick}"/"checkpoint_latest.npz"
    code = digest(source)
    if code != status["archives"][source.parent.name]["npz"]:
        raise ValueError("Changed anchor")
    with np.load(source, allow_pickle=False) as z:
        b = z["state__base_need"]
        level = z["state__needs_level"]
        extra = z["state__market__previous_elastic_need"]
        outstanding = z["state__need"]
    if (b.shape!=(len(goal),len(base)) or np.any(b!=base) or
            not np.isfinite(extra).all() or np.any(extra<0) or np.any(outstanding < 0)):
        raise ValueError("Incompatible checkpoint")
    wanted = b + np.maximum(level[:,None]-np.float32(1.),np.float32(0))*extra
    wanted[level<np.float32(threshold)] = b[level<np.float32(threshold)]
    got = wanted.astype(float)-outstanding
    for recorded, exact in ((goal,wanted.sum(axis=1,dtype=float)/base.sum()),
                            (living,got.sum(axis=1)/base.sum()), (fixed,(got/base).min(axis=1))):
        np.testing.assert_array_equal(recorded,exact)
    direct = (wanted/base).min(axis=1)
    weights = extra/extra.astype(float).sum()
    np.testing.assert_allclose(full,direct,rtol=RTOL)
    np.testing.assert_allclose(comp,weights,rtol=RTOL,atol=1.e-11)
    return dict(checkpoint=code, people=len(goal), max_relative=float(np.max(np.abs(full/direct-1.))),
                composition_error=float(np.abs(weights-comp).max()), min_ratio=float((weights*base.sum()/base).min()))


def collect(rows, m):
    if not rows:
        raise ValueError("Empty window")
    stats = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("low","high","cycle")}
    for name in ("low","high"):
        stats[name] = np.bincount([r[name] for r in rows],minlength=m).tolist()
    np.testing.assert_allclose(stats["difference"],stats["mix"]+stats["unfilled"],rtol=0.,atol=1.e-10)
    return stats


def trial(path, ref, m, seed, policy, native):
    manifest = json.loads((path/"trial.json").read_bytes())
    cfg = manifest["config"]
    size = validate(manifest,m,seed,policy,native)
    if (digest(path/"complete.json")!=ref["meta"] or digest(path/"trial.json")!=ref["settings"]
            or not cfg["basic_round_elastic"] or cfg["experimental_consumption_rule"]!="baseline"):
        raise ValueError("Incompatible scenario")
    status = verified_states(path,manifest)
    base = np.arange(1,m+1,dtype=float)**2
    if size != base.sum() or status["cycles"]!=500:
        raise ValueError("Unexpected time budget or interval")
    rows, checks = [], {}
    for last in schedule(0,500):
        if last<=100:
            continue
        data = path/f"block_{last}.npz"
        log = path/f"rows_{last}.json"
        if any(digest(f)!=status["blocks"][str(last)][f.name] for f in (data,log)):
            raise ValueError("Changed measurement block")
        records = json.loads(log.read_bytes())
        with np.load(data,allow_pickle=False) as z:
            panel = [z[k] for k in ("target","living","fixed")]
        if any(x.shape!=(25,10000) for x in panel):
            raise ValueError("Partial panel")
        for r,goal,achieved,fixed in zip(records,*panel,strict=True):
            tick = r["cycle"]
            if tick != 101+len(rows):
                raise ValueError("Unordered measures")
            decomposition_row,full,weights = decomposition(base,r["products"]["need"],goal,achieved,fixed)
            if tick in ANCHORS:
                checks[str(tick)] = anchor(path,status,tick,base,full,weights,goal,achieved,fixed,
                                           cfg["small_needs_increase"])
            rows.append(dict(cycle=tick,**decomposition_row))
    if len(rows)!=400 or len(checks)!=len(ANCHORS):
        raise ValueError("Missing controls")
    summary = {f"{i}-{j}":collect(rows[i-101:j-100],m) for i,j in WINDOWS}
    for key in summary.keys() & ref["summary"].keys():
        row, expected = summary[key],ref["summary"][key]
        np.testing.assert_allclose([row["living"],row["fixed"]],
                                   [expected["living_standard_median"],expected["fixed_basket_living_standard_median"]],
                                   rtol=2.e-6)
    return dict(rows=rows,windows=summary,checks=checks)


def measure(root,small,large):
    macro = root/"price_assortment_summary.json"
    d = json.loads(macro.read_bytes())
    if any(digest(Path(__file__).with_name(k)) != v for k,v in d["methods"].items()):
        raise ValueError("Changed source of aggregate consumption")
    result = {}
    for arm in POLICIES:
        for seed in SEEDS:
            case = result.setdefault(arm,{}).setdefault(str(seed),{})
            for folder,m in ((small,30),(large,100)):
                original = d["pairs"][arm][str(seed)][str(m)]
                case[str(m)] = trial(folder/f"{seed}_{arm}",original,m,seed,arm,d["native"])
                print(arm,seed,m,"basket checks passed",flush=True)
    return dict(macro=digest(macro),script=digest(Path(__file__)),pairs=result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,measure(args.results,args.narrow,args.wide))
