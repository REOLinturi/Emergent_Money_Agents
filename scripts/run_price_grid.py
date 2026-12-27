"""Fill the eight missing observations in the 2 x 2 x 3 scale comparison.

No resizing of stored states and no substitution of people across populations.
The original ten delivery experiments remain frozen.
"""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.continue_price_network import schedule, commit_state, verified_states
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config
from scripts.price_assortment_budgets import INITIAL
from scripts.price_ladder import evaluate, analyze
from scripts.price_ladder_followup import FIELDS, follow
from scripts.price_matched_scale import SEEDS
from scripts.price_pause_routes import RULE
from scripts.run_price_assortment import signature, observations
from scripts.run_price_network import measure, write_block

END = 500
PILOT = 50
RESTARTS = (40, 150, 300, 450)
NEW = ((10000, 30, "P"), (3000, 100, "A"), (3000, 100, "P"), (3000, 100, "V"))
METHODS = (Path(__file__).name, "price_assortment_budgets.py", "price_material_audit.py",
           "price_welfare_audit.py", "price_ladder.py", "price_ladder_followup.py",
           "price_pause_routes.py", "price_matched_scale.py")
POLICIES = dict(A="buffer", P="pause", V="stocked")


def config(n, m, treatment, seed):
    if n not in (3000, 10000) or m not in (30, 100) or seed not in SEEDS or treatment not in RULE:
        raise ValueError("Unregistered scale cell")
    c = scaled_config(seed, RULE[treatment], n, m, 100)
    a = scaled_config(seed, RULE["A"], 3000, 30, 100)
    if (c != replace(a, population=n, goods=m, demand_candidates=m, supply_candidates=m,
                     experimental_surplus_rule=POLICIES[treatment])
            or c.acquaintances != 100 or c.active_acquaintances != 100
            or c.cycle_time_budget != sum((i+1)**2 for i in range(m))):
        raise ValueError("Unmatched price or scale settings")
    return c


def source(runs, out, n, m, label, seed):
    config(n, m, label, seed)
    if (n, m, label) in NEW:
        parent = out/f"{n}_{m}"
    elif n == 3000:
        parent = runs/"price_validation"
    elif m == 30:
        parent = runs/"price_ten"
    else:
        parent = runs/("price_pause" if label == "P" else "price_assortment")
    return parent/f"{seed}_{RULE[label]}"


def verify_existing(runs, out, native):
    manifest = {}
    for seed in SEEDS:
        for n in (3000,10000):
            for m in (30,100):
                for label in RULE:
                    if (n,m,label) in NEW:
                        continue
                    folder = source(runs, out, n, m, label, seed)
                    meta = json.loads((folder/"trial.json").read_bytes())
                    if (meta["config"] != asdict(config(n,m,label,seed))
                            or meta.get("binary",meta.get("native")) != native):
                        raise ValueError(f"{folder}: changed settings")
                    key = "complete.json" if n == 10000 else "verified.json"
                    status = json.loads((folder/key).read_bytes())
                    if (status["cycles"] != END or (n == 10000 and status["manifest"] != meta)
                            or (n == 3000 and (status["binary"] != native
                                               or status["config"] != meta["config"]))):
                        raise ValueError(f"{folder}: incomplete control")
                    manifest[folder.as_posix()] = {f:digest(folder/f) for f in (key, "trial.json")}
    if len(manifest) != 16:
        raise ValueError("Incomplete scale controls")
    return manifest


def initial_proof(n, m, seed):
    controls = dict(array_fields(SimulationEngine.create(config(n,m,"A",seed)).state))
    for label in "PV":
        arrays = dict(array_fields(SimulationEngine.create(config(n,m,label,seed)).state))
        if (not controls or controls.keys() != arrays.keys()
                or any(x.dtype != arrays[k].dtype or not np.array_equal(x, arrays[k])
                       for k,x in controls.items())):
            raise ValueError("Unmatched initial arrays")
    return dict(shape=[n,m,100], seed=seed, fields=len(controls))


def step(e, observe=False):
    s = e.state
    before = s.purchase_price.copy(), s.sales_price.copy()
    speed = s.efficiency.copy()
    if observe:
        pre = {k:getattr(s,k).copy() for k in (*INITIAL, "stock", "period_time_debt")}
        pre["efficiency"] = speed
        elastic = s.market.elastic_need.copy()
    account, pair, record = measure(e,None)
    trades = as_trades(e)
    record.update(observations(e.config, e.state, before, speed, trades))
    vote = evaluate(e.config, pre, e.state, trades, elastic) if observe else None
    return account, pair, record, vote


def check_step(folder, index, config_, last):
    status = json.loads((folder/"complete.json").read_bytes())
    name = f"state_{index}"
    if name not in status["archives"] or not index < last <= status["cycles"]:
        raise ValueError("Missing complete restart")
    for ext,signature_ in status["archives"][name].items():
        if digest(folder/name/f"checkpoint_latest.{ext}") != signature_:
            raise ValueError("Unverified checkpoint")
    for path in (folder/f"block_{last}.npz", folder/f"rows_{last}.json"):
        if digest(path) != status["blocks"][str(last)][path.name]:
            raise ValueError(f"{path}: changed record")
    e = load_checkpoint(folder/name)
    if e.config != config_ or e.cycle != index:
        raise ValueError("Mismatched restart state")
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    values, _, row, _ = step(e, True)
    original = json.loads((folder/f"rows_{last}.json").read_bytes())[0]
    if row["cycle"] != index+1 or row != original:
        raise ValueError(f"Different history at {index+1}")
    with np.load(folder/f"block_{last}.npz",allow_pickle=False) as t:
        for k,x in values.items():
            np.testing.assert_array_equal(t[k][0], x, err_msg=k)
    return dict(cycle=e.cycle, attempts=row["metrics"]["proposed_trade_count"],
                trades=row["prices"]["trades"], columns=len(values), decisions=row["decisions"])


def validate_late(votes, accounts, treatment):
    if len(votes) != 50 or len(accounts) != 50:
        raise ValueError("Incomplete ladder history")
    days = analyze(votes)
    data = {k:np.stack([day[k] for day in votes]) for k in votes[0]}
    panel = {k:np.stack([day[k] for day in accounts]) for k in FIELDS}
    homes = follow(panel,data)
    result = days["samples"]["all"]
    if (result["turns"] != panel["living"].size
            or (treatment in ("A","P") and result["step_50_margin_50"] != result["rise"])
            or (treatment == "V" and result["padded"] != result["rise"])):
        raise ValueError("Promotion decisions differ")
    return dict(decisions=days, households=homes)


def trial(runs, out, seed, cell, stop, manifest):
    if cell not in NEW or stop not in (PILOT, END):
        raise ValueError("Unsupported cell or stopping point")
    n, m, label = cell
    cfg = config(n,m,label,seed)
    folder = source(runs,out,n,m,label,seed)
    meta = signature(cfg,RULE[label],END)
    proof = dict(old=manifest, initial=initial_proof(n,m,seed),
                 methods={k:digest(Path(__file__).with_name(k)) for k in METHODS})
    if meta["priority"] != 64 or meta["workers"] != 8:
        raise ValueError("Use the designated idle worker")
    cuts = schedule(0,END)
    if folder.exists():
        if (json.loads((folder/"trial.json").read_bytes()) != meta
                or json.loads((folder/"paired.json").read_bytes()) != proof):
            raise ValueError("Changed inputs or measurement method")
    else:
        if stop != PILOT:
            raise ValueError("Pilot first")
        folder.mkdir(parents=True)
        _atomic_write_json(folder/"trial.json",meta)
        _atomic_write_json(folder/"paired.json",proof)
    if (folder/"complete.json").exists():
        status = verified_states(folder,meta,deep=True)
        if status["cycles"] > stop:
            raise ValueError("Cannot shorten trial")
        e = load_checkpoint(folder/status["resume"])
    else:
        status = dict(manifest=meta, cycles=0, blocks={}, archives={})
        e = SimulationEngine.create(cfg)

    def verify(limit):
        result = check_step(folder, cuts[cuts.index(limit)-1], cfg,limit)
        ticket = folder/f"replay_{result['cycle']}.json"
        if ticket.exists():
            if json.loads(ticket.read_bytes()) != result:
                raise ValueError("Different restart results")
        else:
            _atomic_write_json(ticket,result)

    if stop == END:
        if status["cycles"] < PILOT:
            raise ValueError("Partial pilot; finish pilot first")
        pilot = json.loads((folder/"checked_50.json").read_bytes())
        if (pilot["cycles"] != PILOT or pilot["controls"] != digest(folder/"paired.json")
                or pilot["trial"] != digest(folder/"trial.json")
                or pilot["replays"] != {"41":digest(folder/"replay_41.json")}
                or any(status["blocks"][str(i)] != pilot["blocks"][str(i)] for i in cuts if i <= PILOT)
                or status["archives"]["state_40"] != pilot["archives"]["state_40"]):
            raise ValueError("Invalid pilot marker")
        verify(PILOT)
    votes, accounts = [], []
    if 450 < e.cycle < END:
        # Reconstruct the late samples exactly if interrupted at a committed block.
        prior = load_checkpoint(folder/"state_450")
        prior._inventory_choice_stride = 1_000_000
        prior._trace_price_attempts = True
        reference = json.loads((folder/"rows_475.json").read_bytes())
        if e.cycle != 475 or len(reference) != 25:
            raise ValueError("Wrong middle block")
        with np.load(folder/"block_475.npz",allow_pickle=False) as t:
            checked = {k:t[k] for k in FIELDS}
        for j,expected in enumerate(reference):
            v,_,row,d = step(prior,True)
            if row != expected:
                raise ValueError("Late replay differs")
            for k,x in checked.items():
                np.testing.assert_array_equal(x[j],v[k])
            votes.append(d)
            accounts.append(v)
        del prior
    for limit in cuts:
        if not status["cycles"] < limit <= stop:
            continue
        if e.cycle != status["cycles"] or e.config != cfg:
            raise ValueError("Mismatched state")
        e._inventory_choice_stride = 1_000_000
        e._trace_price_attempts = True
        start = perf_counter()
        rows, log, edges = [], [], []
        while e.cycle < limit:
            v,edge,entry,decision = step(e, e.cycle in (0,1,39,40) or e.cycle >= 450)
            rows.append(v)
            log.append(entry)
            if edge is not None:
                edges.append(edge)
            if e.cycle > 450:
                votes.append(decision)
                accounts.append(v)
        status["blocks"][str(limit)] = write_block(folder,limit,rows,log,edges,e.state)
        if limit == END:
            observation = validate_late(votes,accounts,label)
            _atomic_write_json(folder/"ladder.json",observation)
        commit_state(e,folder,status)
        print(n,m,seed,label,limit,round((perf_counter()-start)/len(log),3),
              "s/recorded cycle",flush=True)
    status = verified_states(folder,meta,deep=True)
    for index in RESTARTS:
        if index < stop and (index != 40 or stop == PILOT):
            verify(cuts[cuts.index(index)+1])
    checkpoint = folder/f"checked_{stop}.json"
    audit = dict(cycles=stop, controls=digest(folder/"paired.json"), trial=digest(folder/"trial.json"),
                 archives=status["archives"], blocks=status["blocks"],
                 replays={str(i+1):digest(folder/f"replay_{i+1}.json") for i in RESTARTS if i<stop},
                 people=digest(folder/"ladder.json") if stop == END else None)
    if checkpoint.exists() and json.loads(checkpoint.read_bytes()) != audit:
        raise ValueError("Inconsistent trial verification")
    _atomic_write_json(checkpoint,audit)
    print(folder.as_posix(),"verified",stop,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("runs/price_grid"))
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--goods",type=int,choices=(30,100),required=True)
    p.add_argument("--stop",type=int,choices=(PILOT,END),required=True)
    opts = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        controls = verify_existing(opts.runs,opts.out,digest(native_binary_path()))
        for seed in SEEDS:
            for run in NEW:
                if run[1] == opts.goods:
                    trial(opts.runs,opts.out,seed,run,opts.stop,controls)
