"""Run the three report-scale arms serially, each with its own resumable artifacts."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.config import SimulationConfig
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import run_long_simulation
from emergent_money.power_guard import AwakeGuard


def configurations(seed):
    base = SimulationConfig(population=3000, goods=30, acquaintances=100, active_acquaintances=100,
        demand_candidates=30, supply_candidates=30, seed=seed, tce_f64=True,
        experimental_native_stage_math=True, experimental_agent_basket_planning=True,
        experimental_session_replan_after_trade=True, experimental_local_liquidity_stock_bias=1.,
        experimental_aspirational_stock_target=2., experimental_transparency_learning_mode='recent-count',
        experimental_endogenous_standardization_strength=.5)
    wide = replace(base, experimental_stock_f64=True)
    return dict(control=base, wide=wide, both=replace(wide, experimental_no_roundtrip=True))


def stock_config(data):
    # Older comparison files predate the optional inventory policies.
    return {"experimental_trade_memory": False, "experimental_inventory_bid_limit": False,
            "experimental_personal_prices": False, "experimental_retail_price_window": 1,
            "experimental_retail_replacement_floor": False, "experimental_retail_step": False,
            "experimental_price_gross_outflow": False, "experimental_retail_floor_in_scarcity": False,
            "experimental_liquidity_single_inflow": False, "experimental_producer_deliveries": False,
            "experimental_complete_price_observations": False, "experimental_surplus_rule": "legacy",
            "experimental_consumption_rule": "proportional", "experimental_retail_hold_bid": False,
            **data}


def stock_configs(configs):
    return {name: stock_config(data) for name, data in configs.items()}


def current_cycle(folder, cfg):
    checkpoint = folder / 'checkpoint_latest.json'
    metrics = folder / 'metrics.jsonl'
    if not checkpoint.exists():
        if metrics.exists() or (folder / 'checkpoint_latest.npz').exists():
            raise RuntimeError(f'Incomplete first checkpoint in {folder}')
        return 0
    metadata = json.loads(checkpoint.read_text(encoding='utf-8'))
    cycle = metadata['cycle']
    if stock_config(metadata['config']) != asdict(cfg) or not (folder / 'checkpoint_latest.npz').exists():
        raise RuntimeError(f'Configuration mismatch or incomplete checkpoint in {folder}')
    last = metrics.read_text(encoding='utf-8').splitlines()[-1]
    if json.loads(last)['cycle'] != cycle:
        raise RuntimeError(f'Metrics and checkpoint disagree in {folder}')
    return cycle


def run(root, target, seed, chunk, resume):
    if getattr(_load_native_search_module(), 'BASKET_TCE_ABI', 0) != 1:
        raise RuntimeError('Select the isolated TCE build before starting')
    configs = configurations(seed)
    manifest = dict(native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
                    configs={k: asdict(c) for k, c in configs.items()})
    path = root / 'comparison.json'
    if resume:
        recorded = json.loads(path.read_text(encoding='utf-8'))
        recorded["configs"] = {k: stock_config(v) for k, v in recorded["configs"].items()}
        if recorded != manifest:
            raise RuntimeError('Refusing to mix different experiments')
    else:
        root.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    cycles = {}
    logs = {}
    for arm, cfg in configs.items():
        folder = root / arm
        folder.mkdir(exist_ok=True)
        cycles[arm] = current_cycle(folder, cfg)
        logs[arm] = folder / 'runner.log'
        with logs[arm].open('a', encoding='utf-8') as log:
            print(f'pid={os.getpid()} target_cycle={target} arm={arm}', file=log)
    last_finish = {}
    with AwakeGuard():
        while min(cycles.values()) < target and not (root / 'pause').exists():
            arm = min(cycles, key=cycles.get)
            start = cycles[arm]
            count = min(chunk, target-start)
            folder = root / arm
            with logs[arm].open('a', encoding='utf-8') as log:
                print(f'starting chunk from_cycle={start} chunk_cycles={count}', file=log, flush=True)
                result = run_long_simulation(config=configs[arm], checkpoint_dir=folder,
                    resume_from=folder if start else None, cycles=count, sample_every=1,
                    checkpoint_every=5, compress_checkpoint=False)
                end = result['end_cycle']
                if end != start + count or result['config'] != asdict(configs[arm]):
                    raise RuntimeError(f'Unexpected run state in {folder}')
                cycles[arm] = end
                now = perf_counter()
                # The dashboard ETA must include time waiting for the other arms.
                if arm in last_finish:
                    print(f'long_run start={start} end={end} seconds={now-last_finish[arm]:.3f}', file=log)
                last_finish[arm] = now
                print(datetime.now(timezone.utc).isoformat(), arm, end, result['runtime_seconds'], flush=True)
    print('finished' if min(cycles.values()) >= target else 'paused', cycles, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--cycles', type=int, default=500)
    parser.add_argument('--chunk', type=int, default=10)
    parser.add_argument('--seed', type=int, default=2009)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.cycles, args.chunk) < 1:
        parser.error('Cycles and chunk must be positive')
    os.environ['EM_NATIVE_BASKET_SEARCH'] = 'optimized'
    _worker_setup(8)
    run(args.root, args.cycles, args.seed, args.chunk, args.resume)
