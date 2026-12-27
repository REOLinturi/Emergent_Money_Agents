"""Verify ordered partial or full actor stages, without a full-cycle claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import COUNTERS, compare_states, _worker_setup
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_actor_driver import DeviceActorBasketPopulation
from emergent_money.basket_gpu_lazy_scores import LazyBasketPopulation
from emergent_money.basket_gpu_quantity_probe import QuantityBasketPopulation
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--actors', type=int, default=128)
    parser.add_argument('--all-actor-phases', action='store_true')
    parser.add_argument('--device-actor-batch', type=int, choices=range(1, 9))
    parser.add_argument('--lazy-scores', action='store_true')
    parser.add_argument('--initial-eligible-scores',action='store_true')
    parser.add_argument('--quantity-gain-sqrt',action='store_true')
    parser.add_argument('--quantity-cap-shortcut',action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.actors <= 0:
        parser.error('actors must be positive')
    if args.device_actor_batch and not args.all_actor_phases:
        parser.error('Device driver verification requires --all-actor-phases')
    if args.lazy_scores and args.device_actor_batch:
        parser.error('Lazy scores and device driver are independent trials')
    if args.initial_eligible_scores and not args.lazy_scores:
        parser.error('--initial-eligible-scores requires --lazy-scores')
    quantity_trial=args.quantity_gain_sqrt or args.quantity_cap_shortcut
    if quantity_trial and (args.lazy_scores or args.device_actor_batch):
        parser.error('Quantity arithmetic trial excludes other computational trials')
    _worker_setup(8)
    native = _load_native_search_module()
    panels = []
    with AwakeGuard():
        for checkpoint in args.checkpoint:
            oracle = load_checkpoint(checkpoint)
            gpu = (DeviceActorBasketPopulation(oracle, batch_actors=args.device_actor_batch)
                if args.device_actor_batch else LazyBasketPopulation(oracle,
                    precompute_eligible=args.initial_eligible_scores) if args.lazy_scores else
                QuantityBasketPopulation(oracle,gain_sqrt=args.quantity_gain_sqrt,
                    cap_shortcut=args.quantity_cap_shortcut) if quantity_trial else ResidentBasketPopulation(oracle))
            runner = LegacyCycleRunner(oracle)
            agents = np.linspace(0, oracle.config.population-1,
                min(args.actors, oracle.config.population), dtype=np.int32)
            if args.all_actor_phases:
                events = [(int(actor), phase) for actor in agents for phase in range(5)]
                native.run_basket_agent_events(oracle, events)
                gpu.run_actor_events(events)
            else:
                for actor in agents:
                    gpu.prepare_consumption(int(actor))
                    runner._prepare_agent_for_consumption(int(actor))
                    counts = gpu.run_sessions([actor], deal_type=2)[0]
                    totals = native.run_phenomenon_session_stage(runner, 2,
                        np.array([actor], np.int32), gpu.max_attempts)
                    assert counts == totals[:2]
                    gpu.produce_need(int(actor))
                    runner._produce_need(int(actor))
            actual = gpu.export_engine()
            mismatch = compare_states(oracle, actual)['mismatches']
            if mismatch:
                from emergent_money.agent_wave_probe import array_fields
                left, right = dict(array_fields(oracle.state)), dict(array_fields(actual.state))
                for row in mismatch:
                    name=row['field']
                    indices=np.argwhere(left[name]!=right[name])[:8]
                    row['samples']=[dict(index=i.tolist(), expected=float(left[name][tuple(i)]),
                        actual=float(right[name][tuple(i)])) for i in indices]
            assert not mismatch, mismatch
            assert all(getattr(oracle, name) == getattr(actual, name) for name in COUNTERS)
            assert actual.cycle == oracle.cycle and actual.history == oracle.history
            result = dict(checkpoint=str(Path(checkpoint).resolve()), cycle=oracle.cycle,
                population=oracle.config.population, goods=oracle.config.goods,
                friends=oracle.config.acquaintances, actors=len(agents),
                all_actor_phases=args.all_actor_phases, period_kernel_sha256=gpu.period_hash,
                exact_all_arrays_counters_metadata=True, stages_kernel_sha256=gpu.stages_hash,
                population_kernel_sha256=gpu.kernel_hash, session_kernel_sha256=gpu.session.source_hash,
                device_actor_batch=args.device_actor_batch,
                lazy_scores=args.lazy_scores,
                initial_eligible_scores=args.initial_eligible_scores,
                quantity_gain_sqrt=args.quantity_gain_sqrt,
                quantity_cap_shortcut=args.quantity_cap_shortcut,
                lazy_scores_sha256=getattr(gpu.session,'lazy_score_hash',None),
                device_driver_sha256=getattr(gpu, 'driver_hash', None),
                device_driver_inputs=getattr(gpu, 'driver_source_hashes', None),
                stats=gpu.stats)
            panels.append(result)
            print(json.dumps({k:v for k,v in result.items() if k!='stats'}), flush=True)
            del gpu
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(panels=panels, scope='ordered partial stages only; '
        'not complete cycles or a production resume checkpoint'), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
