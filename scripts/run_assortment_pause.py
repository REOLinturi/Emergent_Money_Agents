"""Run the registered middle arm only, against the two original 100-good histories."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.check_price_assortment import compare
from scripts.continue_price_network import schedule, commit_state, verified_states
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config
from scripts.price_assortment_budgets import INITIAL, shadow
from scripts.price_assortment_summary import SEEDS, POLICIES, validate
from scripts.run_price_assortment import signature, observations
from scripts.run_price_network import measure, write_block

ARM = "pause-hold"
END = 500
FILES = ("run_assortment_pause.py", "price_assortment_budgets.py", "price_material_audit.py",
         "price_welfare_audit.py", "price_assortment_summary.py", "check_price_assortment.py")


def matched(seed):
    if seed not in SEEDS:
        raise ValueError("Unregistered seed")
    c = scaled_config(seed, ARM, 10000, 100, 100)
    for reference in POLICIES:
        other = scaled_config(seed, reference, 10000, 100, 100)
        if c != replace(other, experimental_surplus_rule="pause") or c == other:
            raise ValueError("More than the private budget changed")
    return c


def start_proof(root, c, native):
    """Match every initial array, not just the generator seed."""
    reference = {}
    base = dict(array_fields(SimulationEngine.create(c).state))
    for arm in POLICIES:
        folder = root/f"{c.seed}_{arm}"
        meta = json.loads((folder/"trial.json").read_bytes())
        validate(meta, 100, c.seed, arm, native)
        done = verified_states(folder, meta)
        if done["cycles"] != END:
            raise ValueError("Incomplete paired control")
        reference[arm] = digest(folder/"complete.json")
        cfg = scaled_config(c.seed, arm, 10000, 100, 100)
        arrays = dict(array_fields(SimulationEngine.create(cfg).state))
        if (not base or arrays.keys() != base.keys()
                or any(a.dtype != arrays[k].dtype or not np.array_equal(a, arrays[k])
                       for k, a in base.items())):
            raise ValueError("Unmatched initial state")
    return dict(control=reference, fields=len(base),
                scripts={k:digest(Path(__file__).with_name(k)) for k in FILES})


def pause_vote(c, pre, base, elasticity, trades):
    if c.experimental_surplus_rule != "pause":
        raise ValueError("Not the middle arm")
    # The locked observer computes all three choices, naming A the actual one.
    reference = replace(c, experimental_surplus_rule="buffer")
    vote = shadow(reference, pre, base, elasticity, trades)
    vote["actual"] = vote["p"]
    return vote


def advance(e):
    state = e.state
    before = state.purchase_price.copy(), state.sales_price.copy()
    speed = state.efficiency.copy()
    # Gate the initial episodes and the first turn following the c40 restart.
    if e.cycle in (0, 1, 39, 40):
        pre = {k:getattr(state,k).copy() for k in (*INITIAL, "stock", "period_time_debt")}
        pre["efficiency"] = speed
        elasticity = state.market.elastic_need.copy()
    else:
        pre = None
    data, edge, row = measure(e, None)
    trades = as_trades(e)
    row.update(observations(e.config, e.state, before, speed, trades))
    if pre is not None:
        vote = pause_vote(e.config, pre, e.state.base_need, elasticity, trades)
        np.testing.assert_array_equal(vote["actual"], e.state.needs_level)
    return data, edge, row


def trial(root, control, seed, stop):
    cuts = schedule(0, END)
    if stop not in cuts or stop < 50:
        raise ValueError("Stop after the first tested restart or at a later full block")
    c = matched(seed)
    folder = root/f"{seed}_{ARM}"
    stamp, extra = folder/"trial.json", folder/"matched.json"
    meta = signature(c, ARM, END)
    proof = start_proof(control, c, meta["native"])
    if folder.exists():
        if json.loads(stamp.read_bytes()) != meta or json.loads(extra.read_bytes()) != proof:
            raise ValueError("Different settings, paired controls or scripts")
    else:
        folder.mkdir(parents=True)
        _atomic_write_json(stamp, meta)
        _atomic_write_json(extra, proof)
    if (folder/"complete.json").exists():
        done = verified_states(folder, meta, deep=True)
        if done["cycles"] > stop:
            raise ValueError("Cannot shorten this run")
        e = load_checkpoint(folder/done["resume"])
    else:
        done = dict(manifest=meta, cycles=0, blocks={}, archives={})
        e = SimulationEngine.create(c)
    for limit in cuts:
        if not done["cycles"] < limit <= stop:
            continue
        if e.cycle != done["cycles"] or e.config != c:
            raise ValueError("Unmatched state")
        e._inventory_choice_stride = 1_000_000
        e._trace_price_attempts = True
        started = perf_counter()
        data, log, edges = [], [], []
        while e.cycle < limit:
            values, edge, row = advance(e)
            data.append(values)
            log.append(row)
            if edge is not None:
                edges.append(edge)
        done["blocks"][str(limit)] = write_block(folder,limit,data,log,edges,e.state)
        commit_state(e,folder,done)
        print(folder.name,limit,round(values["living"].mean(),3),
              round(float(np.median(values["living"])),3),
              round((perf_counter()-started)/len(log),3),flush=True)
        if limit == 50:
            compare(folder, [40])
    verified_states(folder,meta,deep=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/price_pause"))
    p.add_argument("--control", type=Path, default=Path("runs/price_assortment"))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--stop", type=int, required=True)
    opt = p.parse_args()
    if len(set(opt.seeds)) != len(opt.seeds):
        p.error("Duplicate seed")
    _worker_setup(8)
    with AwakeGuard():
        for seed in opt.seeds:
            trial(opt.root, opt.control, seed, opt.stop)
