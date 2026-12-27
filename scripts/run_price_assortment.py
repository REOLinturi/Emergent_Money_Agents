"""Report payment diversity for arbitrary catalogues; retain the signed 30-good control."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.continue_price_network import (commit_state, product_observations, schedule,
                                             verified_states)
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import scaled_config
from scripts.run_price_network import POLICIES, measure, write_block
from scripts.run_price_trials import diagnostics

SOURCES = ("run_price_assortment.py", "measure_price_cycles.py", "continue_price_network.py",
           "run_price_network.py", "price_network_accounts.py", "run_price_trials.py",
           "mature_capture.py", "benchmark_price_search.py")


def payment_detail(trades, ask, base):
    """Count each (actor, payment) once, irrespective of how many purchases it settled."""
    n, m = ask.shape
    if base.shape != (m,) or not np.isfinite(base).all() or np.any(base <= 0):
        raise ValueError("Invalid catalogue")
    if n*m*m >= 2**63:
        raise ValueError("Payment keys would overflow")
    direct = ~trades["inventory"]
    a, x, y = (trades[k][direct].astype(np.int64) for k in ("actor", "x", "y"))
    if (np.any(x == y) or np.any(a < 0) or np.any(a >= n)
            or np.any(x < 0) or np.any(y < 0) or np.any(x >= m) or np.any(y >= m)):
        raise ValueError("Invalid direct purchase")
    paid = trades["y_gross"][direct] * ask[a, y]
    if not np.isfinite(paid).all() or np.any(paid <= 0):
        raise ValueError("Invalid private outlay")
    # Identity of the good received is not a bit position in a machine word.
    keys = np.unique((a*m + y)*m + x)
    positions, breadth = np.unique(keys // m, return_counts=True)
    by_good = dict(
        pay_value=np.bincount(y, weights=paid, minlength=m),
        pay_people=np.bincount(positions % m, minlength=m),
        pay_diverse=np.bincount(positions[breadth >= 2] % m, minlength=m),
        pay_pairs=np.bincount(positions % m, weights=breadth, minlength=m),
    )
    rare = np.zeros(m, bool)
    rare[np.argsort(base, kind="stable")[:(m+3)//4]] = True
    in_group = rare[positions % m]
    totals = dict(consume=len(y), consumption_value=float(paid.sum()),
                  rare_consume=int(rare[y].sum()), rare_value=float(paid[rare[y]].sum()),
                  used=len(positions), used_rare=int(in_group.sum()),
                  diverse=int((breadth >= 2).sum()), diverse_rare=int((in_group & (breadth >= 2)).sum()))
    return rare, totals, {k: v.tolist() for k, v in by_good.items()}


def observations(cfg, state, before, speed, trades):
    exceptions = []
    # The original control remains byte-for-byte reproducible. Its private loss
    # audit is general; replace all narrow payment/rarity fields before publishing.
    prices = diagnostics(before, trades, state, exceptions)
    if prices["loss"]:
        raise ValueError(f"Material private loss {exceptions[:2]}")
    if len(exceptions) != prices["negative"]:
        raise ValueError("Missing repricing exceptions")
    products = product_observations(cfg, state, speed, trades)
    rare, current, extra = payment_detail(trades, before[1], cfg.base_need_vector())
    retail = state.role == 11
    jumps = state.sales_price >= before[1]*1.2
    current.update(rare_merchants=int(retail[:, rare].sum()),
                   rare_jumps=int((retail & jumps)[:, rare].sum()))
    if cfg.goods == 30 and any(prices[k] != v for k, v in current.items()):
        raise ValueError("Generalized payment observer changed the control")
    prices.update(current)
    products.update(extra)
    verify_row(prices, products, rare)
    return dict(products=products, prices=prices, exceptions=exceptions)


def verify_row(prices, products, rare):
    pay, value, users, diverse, pairs = (
        np.asarray(products[k]) for k in ("pay","pay_value","pay_people","pay_diverse","pay_pairs"))
    if (rare.dtype != np.bool_ or rare.sum() != (len(rare)+3)//4
            or any(v.shape != rare.shape or not np.isfinite(v).all() or np.any(v < 0)
                   for v in (pay,value,users,diverse,pairs))
            or np.any(diverse > users) or np.any(pairs < users+diverse) or np.any(pairs > pay)
            or np.any(pairs > users+(len(rare)-2)*diverse)
            or np.any((users == 0) != (pay == 0)) or np.any((value == 0) != (pay == 0))):
        raise ValueError("Broken per-good payment counts")
    for x, name, part in ((pay, "consume", "rare_consume"), (users, "used", "used_rare"),
                          (diverse, "diverse", "diverse_rare")):
        if np.any(x != np.floor(x)) or x.sum() != prices[name] or x[rare].sum() != prices[part]:
            raise ValueError("Different position or payment count")
    np.testing.assert_allclose([value.sum(),value[rare].sum()],
                               [prices["consumption_value"],prices["rare_value"]],rtol=1.e-10,atol=0.)


def signature(cfg, arm, end):
    return dict(seed=cfg.seed, arm=arm, start=0, end=end, config=asdict(cfg), source=None,
                original=None, priority=priority(), workers=8, native=digest(native_binary_path()),
                scripts={k: digest(Path(__file__).with_name(k)) for k in SOURCES})


def trial(root, seed, arm, population, goods, end, stop):
    """Record the same measurements as continue_price_network, plus per-good outlays."""
    limits = schedule(0, end)
    if stop not in limits or arm not in POLICIES:
        raise ValueError("Use an existing check boundary and a registered policy")
    folder = root/f"{seed}_{arm}"
    cfg = scaled_config(seed, arm, population, goods, 100)
    meta = signature(cfg, arm, end)
    stamp = folder/"trial.json"
    if stamp.exists():
        if json.loads(stamp.read_bytes()) != meta:
            raise ValueError("Different assortment trial or implementation")
    else:
        folder.mkdir(parents=True, exist_ok=False)
        _atomic_write_json(stamp, meta)
    if (folder/"complete.json").exists():
        done = verified_states(folder, meta)
        if done["cycles"] > stop:
            raise ValueError("Cannot shorten a completed trial")
        engine = load_checkpoint(folder/done["resume"])
    else:
        done = dict(manifest=meta, cycles=0, blocks={}, archives={})
        engine = SimulationEngine.create(cfg)
    if engine.cycle != done["cycles"] or engine.config != cfg:
        raise ValueError("Configuration or restart changed")
    engine._inventory_choice_stride = 1_000_000
    engine._trace_price_attempts = True
    for limit in limits:
        if not engine.cycle < limit <= stop:
            continue
        data, log, edges = [], [], []
        start = perf_counter()
        while engine.cycle < limit:
            s = engine.state
            before = s.purchase_price.copy(), s.sales_price.copy()
            speed = s.efficiency.copy()
            values, edge, row = measure(engine, None)
            row.update(observations(cfg, engine.state, before, speed, as_trades(engine)))
            data.append(values)
            log.append(row)
            if edge is not None:
                edges.append(edge)
        done["blocks"][str(limit)] = write_block(folder,limit,data,log,edges,engine.state)
        commit_state(engine,folder,done)
        print(folder.name,limit,round(values["living"].mean(),3),
              round(float(np.median(values["living"])),3),
              round((perf_counter()-start)/len(data),3),flush=True)
    verified_states(folder,meta,deep=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", nargs="+", choices=POLICIES, default=POLICIES)
    p.add_argument("--population", type=int, default=10000)
    p.add_argument("--goods", type=int, choices=(30, 100), default=100)
    p.add_argument("--end", type=int, default=500)
    p.add_argument("--stop", type=int, help="Stop at a block boundary without changing end")
    options = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        for arm in options.arms:
            trial(options.root, options.seed, arm, options.population, options.goods, options.end,
                  options.stop if options.stop is not None else options.end)
