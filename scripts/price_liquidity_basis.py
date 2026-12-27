"""Shadow stock targets on frozen checkpoints. No trade or model update."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.run_price_trials import configuration, ROOT, SEEDS
from scripts.run_inventory_pairs import STANDARDIZATION_SEEDS
from scripts.price_policy_panel import ADDITIONAL

EPS = float(np.float32(1.e-6))


def targets(engine):
    s, c = engine.state, engine.config
    if c.experimental_exchange_media_reserve_bias != 0. or c.experimental_transparency_learning_mode != "recent-count":
        raise ValueError("This diagnostic requires the recent-count research policy without a second reserve")
    if np.any(s.recent_inventory_inflow>s.recent_purchases):
        raise ValueError("Stock inflow must be a subset of purchases")
    known = s.friend_id >= 0
    count = known.sum(axis=1)[:,None]
    total = np.sum(s.friend_sold,axis=1,dtype=float,where=known[...,None])
    took = known[...,None] & (s.friend_sold > 0)
    breadth = took.sum(axis=1)
    transparency = np.sum(s.transparency,axis=1,dtype=float,where=took) / np.maximum(breadth,1)
    minimum = c.experimental_local_liquidity_min_sales
    score = transparency * np.sqrt(breadth / np.maximum(count,1))
    volume = np.minimum(1.,total / max(1.,c.history*minimum))
    base = s.stock_limit.astype(float)
    sales = s.recent_sales.astype(float)
    need = s.base_need + (s.needs_level[:,None]-1).clip(min=0)*s.market.elastic_need
    extra = np.minimum(base, need.astype(float)*c.experimental_aspirational_stock_target)
    legacy = s.recent_sales > s.recent_production - need
    aims = (extra>EPS) & (s.stock < extra-EPS)

    def evaluate(source):
        # The source sum is f32 before conversion in the actual native rule.
        flow = (source+s.recent_production).astype(float)
        cover = np.where((sales>EPS) | (flow>EPS), np.minimum(sales,flow)/np.maximum(
                            np.maximum(sales,flow),EPS),1.)
        liquidity = np.clip(score*np.maximum(.25,cover)*volume,0.,1.)
        scale = np.maximum(np.maximum(np.minimum(sales,source),total),max(minimum,1.))
        buffer = np.where((total>=minimum) & (liquidity>EPS),
                          c.experimental_local_liquidity_stock_bias*scale*liquidity,0.)
        target = base+buffer
        wants = (legacy | (target>base+EPS) | aims) & (s.stock<target-need)
        return target, np.where(wants,target-s.stock,0.)

    cases = {"weighted":evaluate(s.recent_purchases+s.recent_inventory_inflow),
             "once":evaluate(s.recent_purchases), "stock_only":evaluate(s.recent_inventory_inflow)}
    return cases


def count(engine, cases):
    s = engine.state
    initial, gap = cases["weighted"]
    out = Counter()
    for label, region in (("all",slice(None)),("rare",slice(8)),("other",slice(8,None))):
        for role, mask in (("positions",np.ones(s.role.shape,bool)),("retail",s.role==11)):
            name = label+"."+role+"."
            selected = mask[:,region]
            def n(arr):
                return int(np.count_nonzero(selected & arr[:,region]))
            out[name+"n"] = n(mask)
            out[name+"buffer"] = n(initial>s.stock_limit+EPS)
            out[name+"eligible"] = n(gap>0)
            out[name+"purchases"] = n(s.recent_purchases>EPS)
            out[name+"stored"] = n(s.recent_inventory_inflow>EPS)
            out[name+"same"] = n((s.recent_inventory_inflow>EPS) & (s.recent_inventory_inflow==s.recent_purchases))
            for variant in ("once","stock_only"):
                new, want = cases[variant]
                delta = new-initial
                prefix = name+variant+"."
                out[prefix+"higher"] = n(delta>EPS)
                out[prefix+"lower"] = n(delta< -EPS)
                out[prefix+"rises_10pct"] = n(new>initial*1.1)
                out[prefix+"falls_10pct"] = n(new<initial*.9)
                out[prefix+"open"] = n((want>0)&(gap==0))
                out[prefix+"close"] = n((want==0)&(gap>0))
                out[prefix+"possible_quantity_change"] = n((want>0)&(gap>0)&(abs(want-gap)>EPS))
    return out


def audit(engine):
    ref = LegacyCycleRunner(engine)
    cases = targets(engine)
    original, gap = cases["weighted"]
    for i, g in zip(np.arange(0,engine.config.population,23),np.arange(
            0,engine.config.population,23) % engine.config.goods):
        np.testing.assert_allclose(ref._surplus_target_stock_limit(i,g), original[i,g],rtol=1.e-10)
    return count(engine, cases)


def report(arms, path):
    result = dict(scope="Static closing positions, ignoring availability of a counterparty and price; "
                        "not decisions or a simulation path", script=digest(Path(__file__)), trials={}, pooled={})
    for arm in arms:
        totals = Counter()
        for seed in (*SEEDS,*STANDARDIZATION_SEEDS):
            name = f"{seed}_{arm}"
            folder = (ROOT if seed in SEEDS else ADDITIONAL)/name
            trials = result["trials"][name] = {}
            for cycle in (40,150,300,490,500):
                source = folder if cycle==500 else folder/f"state_{cycle}"
                e = load_checkpoint(source)
                if e.cycle != cycle or e.config != configuration(seed,arm):
                    raise ValueError("Wrong checkpoint or policy")
                counts = audit(e)
                trials[cycle] = dict(state=digest(source/"checkpoint_latest.npz"),counts=counts)
                totals.update(counts)
        result["pooled"][arm] = totals
    _atomic_write_json(path,result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arms",choices=("window","ledger"),nargs="+",default=["window"])
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report(args.arms,args.out)
