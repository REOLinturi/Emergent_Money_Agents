"""Paired, short simulations to distinguish stock bookkeeping and reversal effects."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import _metrics_payload
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_basket_stock import ARMS, balance
else:
    from audit_basket_stock import ARMS, balance


FIELDS = ('living_standard_mean', 'living_standard_median', 'living_standard_gini',
          'stock_value_gini', 'aspiration_shortfall_share', 'production_total',
          'accepted_trade_count', 'inventory_trade_volume', 'stock_total',
          'tce_share_of_output_value', 'spoilage_share_of_output_value',
          'rare_goods_exchange_media_share')


def simulate(config, cycles):
    e = SimulationEngine.create(config)
    snapshots = []
    elapsed = 0.
    for _ in range(cycles):
        opening = e.state.stock.sum(0, dtype=np.float64)
        start = perf_counter()
        snapshot = e.step()
        elapsed += perf_counter() - start
        if not np.isfinite(e.state.stock).all() or e.state.stock.min() < 0:
            raise AssertionError(f'Invalid balance at {e.cycle}')
        data = _metrics_payload(snapshot, e)
        snapshots.append({**{k: data[k] for k in FIELDS},
                          'balance_l1': balance(e, opening)['absolute_error_sum']})
    last_half = snapshots[cycles // 2:]
    means = {k: float(np.mean([row[k] for row in last_half])) for k in last_half[0]}
    series = [r['living_standard_mean'] for r in snapshots]
    return dict(seed=config.seed, seconds=elapsed, second_half_means=means,
                peak_living_standard=max(series), last_living_standard=series[-1],
                living_standard_series=series)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cycles', type=int, default=200)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2009, 2011, 2021])
    args = parser.parse_args()
    if args.cycles < 2:
        parser.error('Need at least two cycles')
    os.environ['EM_NATIVE_BASKET_SEARCH'] = 'optimized'
    _worker_setup(8)
    if getattr(_load_native_search_module(), 'BASKET_STOCK_ABI', 0) != 1:
        parser.error('Select the isolated stock build')
    base = SimulationConfig(population=96, goods=30, acquaintances=30, active_acquaintances=30,
        demand_candidates=30, supply_candidates=30, experimental_native_stage_math=True,
        experimental_agent_basket_planning=True, experimental_session_replan_after_trade=True,
        experimental_local_liquidity_stock_bias=1., experimental_aspirational_stock_target=2.,
        experimental_transparency_learning_mode='recent-count',
        experimental_endogenous_standardization_strength=.5)
    report = dict(config=asdict(base), cycles=args.cycles, seeds=args.seeds, flags=ARMS,
                  native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  arms={k: [] for k in ARMS})
    with AwakeGuard():
        for i, seed in enumerate(args.seeds):
            names = list(ARMS)
            for name in names[i % len(names):] + names[:i % len(names)]:
                wide, guard = ARMS[name]
                result = simulate(replace(base, seed=seed, experimental_stock_f64=wide,
                                          experimental_no_roundtrip=guard), args.cycles)
                report['arms'][name].append(result)
                print(seed, name, round(result['seconds'], 2),
                      result['second_half_means']['living_standard_mean'], flush=True)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
