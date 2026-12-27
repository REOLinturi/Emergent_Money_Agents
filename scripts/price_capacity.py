"""Technology and material bounds for one good. No optimizing agent or market feedback."""
import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.run_price_trials import configuration


def capacity(cfg):
    """Fixed point for a gifted, dedicated producer; no market-size assumption."""
    base = cfg.base_need_vector().astype(float)
    if not 0.<=cfg.activity_discount<1. or cfg.history<1 or (base<=0).any():
        raise ValueError("Invalid technology")
    h = cfg.history*base
    time = cfg.cycle_time_budget
    scale = time/(1.-cfg.activity_discount)
    speed = np.maximum(cfg.gifted_efficiency_floor,(scale+np.sqrt(scale**2+4*h))/(2*h))
    return speed*time


def scenario(cfg,per_head,population,legs,retention):
    if (population<1 or int(legs)!=legs or legs<0 or not 0.<retention<=1.
            or per_head.shape!=(cfg.goods,) or np.any(per_head<=0)):
        raise ValueError("Invalid hypothetical delivery pattern")
    base = cfg.base_need_vector().astype(float)
    max_output = capacity(cfg)
    total = per_head*population/retention**legs
    count = np.ceil(total/max_output).astype(np.int64)
    # Equal volumes within a good. A small market often cannot sustain peak skill.
    made = total/count
    speed = np.maximum(cfg.gifted_efficiency_floor,
                       np.sqrt((1.+made/(1.-cfg.activity_discount))/(cfg.history*base)))
    fraction = made/speed/cfg.cycle_time_budget
    if np.max(fraction)>1.+1.e-10:
        raise ValueError("Too many hours required even at dedicated output")
    return dict(population=population,legs=legs,retention=retention,per_head=per_head.tolist(),
                required=total.tolist(),equivalents=(total/max_output).tolist(),
                minimum=count.tolist(),first_one=int((count==1).sum()),sum_minima=int(count.sum()),
                steady_speed=speed.tolist(),share_time=fraction.tolist(),
                equal_split_time_people=float(fraction@count))


def observed(folder,scale):
    e = load_checkpoint(folder)
    c,s = e.config,e.state
    need = s.base_need+(s.needs_level[:,None]-np.float32(1)).clip(min=0)*s.market.previous_elastic_need
    low = s.needs_level<np.float32(c.small_needs_increase)
    need[low] = s.base_need[low]
    per = need.mean(axis=0,dtype=float)
    made = s.produced_this_period.astype(float)
    w = made/made.sum(axis=0).clip(min=1e-20)
    eff = 1./np.maximum((w*w).sum(axis=0),1e-20)
    speed = s.efficiency.max(axis=0).astype(float)
    return dict(cycle=e.cycle,population=c.population,active=c.active_acquaintances,
                sha=digest(folder/"checkpoint_latest.npz"),per=per.tolist(),
                ratio=(per/c.base_need_vector()).tolist(),produced=made.sum(axis=0).tolist(),
                producers=(made>0).sum(axis=0).tolist(),effective=eff.tolist(),max_share=w.max(axis=0).tolist(),
                fastest=speed.tolist(),
                at_observed_speed=(c.cycle_time_budget*speed/per).tolist(),
                if_scaled={k:scenario(c,per,scale,legs,ret) for k,legs,ret in (
                    ("zero",0,1.),("two",2,.9),("four",4,.9),("four_costly",4,.8))})


def theory(seed,population):
    table = {}
    for label,m,stride in (("30",30,1),("34",34,3),("100",100,1)):
        c = replace(configuration(seed,"buffer-hold"),population=population,goods=m,
                    base_good_id_stride=stride,demand_candidates=m,supply_candidates=m)
        base = c.base_need_vector().astype(float)
        max_q = capacity(c)
        table[label] = dict(time=c.cycle_time_budget,base=base.tolist(),upper_output=max_q.tolist(),
                            max_users=(max_q/base).tolist(),fixed={
                            k:scenario(c,base*level,population,legs,retention)
                            for k,level,legs,retention in (("base",1,0,1.),("twenty",20,0,1.),
                                                          ("two",20,2,.9),("four",20,4,.9))})
    return table


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--population",type=int,default=10_000)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,dict(script=digest(Path(__file__)),target=args.population,
                bounds=theory(2129,args.population),
                observations={d.as_posix():observed(d,args.population) for d in args.folders}))
