"""Measure all ordered actor phases, excluding common market close/snapshots/I/O."""
from __future__ import annotations

import argparse
import copy
import cProfile
import hashlib
import json
import os
import pstats
import statistics
import time
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import COUNTERS, compare_states, _worker_setup, native_binary_path
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def prepared_clone(source):
    engine = SimulationEngine(source.config, source.backend, copy.deepcopy(source.state))
    engine.cycle, engine.history = source.cycle, copy.deepcopy(source.history)
    LegacyCycleRunner(engine)._reset_cycle_state()
    return engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--actors', type=int)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--profile-actors', type=int, default=0)
    parser.add_argument('--profile-python',action='store_true',
        help='Observational cProfile; blocking driver wait time is NOT pure CPU overhead')
    parser.add_argument('--ascending-prefix',action='store_true',
        help='Use the beginning of the normal actor order instead of an ascending linspace sample')
    args = parser.parse_args()
    if args.repeats <= 0 or args.workers <= 0 or args.profile_actors < 0:
        parser.error('repeats/workers must be positive; profile-actors must be nonnegative')
    _worker_setup(args.workers)
    process = {}
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel.GetPriorityClass.restype = wintypes.DWORD
        process['windows_priority_class'] = int(kernel.GetPriorityClass(kernel.GetCurrentProcess()))
    native = _load_native_search_module()
    trials = []
    with AwakeGuard():
        source = load_checkpoint(args.checkpoint)
        actors = source.config.population if args.actors is None else args.actors
        if not 0 < actors <= source.config.population:
            parser.error('actors must be between 1 and the actual population')
        agents = (np.arange(actors,dtype=np.int32) if args.ascending_prefix else
            np.linspace(0, source.config.population-1, actors, dtype=np.int32))
        events = [(int(actor), phase) for actor in agents for phase in range(5)]
        profiled = agents[np.linspace(0, actors-1, min(args.profile_actors, actors), dtype=int)]
        # Compile every stage before measuring; never warm a measured state.
        warm = prepared_clone(source)
        gpu = ResidentBasketPopulation(warm)
        gpu.run_actor_events(events[:5])
        native.run_basket_agent_events(warm, events[:5], score_lookahead=1,
            target_cache=True, score_precision=32, packed_scores=True)
        del gpu, warm
        for repeat in range(args.repeats):
            oracle = prepared_clone(source)
            start = time.perf_counter()
            gpu = ResidentBasketPopulation(oracle)
            gpu.stream.synchronize()
            import_seconds = time.perf_counter()-start
            profiler=cProfile.Profile() if args.profile_python else None
            if profiler is not None:
                profiler.enable()
            start = time.perf_counter()
            gpu.run_actor_events(events, profile_actors=profiled)
            gpu.stream.synchronize()
            gpu_seconds = time.perf_counter()-start
            if profiler is not None:
                profiler.disable()
            start = time.perf_counter()
            actual = gpu.export_engine()
            export_seconds = time.perf_counter()-start
            start = time.perf_counter()
            native.run_basket_agent_events(oracle, events, score_lookahead=1,
                target_cache=True, score_precision=32, packed_scores=True)
            cpu_seconds = time.perf_counter()-start
            mismatches = compare_states(oracle, actual)['mismatches']
            if mismatches:
                raise AssertionError(mismatches)
            for name in COUNTERS:
                assert getattr(oracle, name) == getattr(actual, name), name
            assert actual.cycle == source.cycle and actual.history == source.history
            trial = dict(repeat=repeat, gpu_actor_seconds=gpu_seconds,
                cpu_optimized_event_seconds=cpu_seconds, import_seconds=import_seconds,
                export_seconds=export_seconds, exact_all_arrays_counters_metadata=True,
                proposed=actual._proposed_trade_count, accepted=actual._accepted_trade_count,
                stats=gpu.stats)
            if profiler is not None:
                rows=[dict(file=file,line=line,function=function,primitive_calls=data[0],
                    calls=data[1],own_seconds=data[2],cumulative_seconds=data[3])
                    for (file,line,function),data in pstats.Stats(profiler).stats.items()]
                trial['python_profile']=dict(
                    top_own=sorted(rows,key=lambda r:r['own_seconds'],reverse=True)[:40],
                    top_cumulative=sorted(rows,key=lambda r:r['cumulative_seconds'],reverse=True)[:40],
                    scope='instrumented dispatch including blocking CUDA waits; not pure CPU time; '
                        'do not sum nested cumulative times or claim a speedup from this profile')
            trials.append(trial)
            print(json.dumps({k: v for k, v in trial.items() if k not in ('stats','python_profile')}), flush=True)
            device = gpu.cp.cuda.runtime.getDeviceProperties(gpu.cp.cuda.runtime.getDevice())['name']
            hashes = dict(population=gpu.kernel_hash, stages=gpu.stages_hash,
                period=gpu.period_hash, session=gpu.session.source_hash)
            del gpu, actual, oracle
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    binary = native_binary_path()
    report = dict(checkpoint=str(Path(args.checkpoint).resolve()), cycle=source.cycle,
        population=source.config.population, goods=source.config.goods,
        friends=source.config.acquaintances, actors=actors, repeats=args.repeats,
        profile_actors=len(profiled),
        profile_python=args.profile_python,
        actor_selection='ascending contiguous prefix' if args.ascending_prefix else 'ascending linspace sample',
        rayon_workers=args.workers, gpu_device=device.decode() if isinstance(device, bytes) else device,
        native_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), kernel_hashes=hashes,
        **process, trials=trials, median_gpu_actor_seconds=statistics.median(t['gpu_actor_seconds'] for t in trials),
        median_cpu_optimized_event_seconds=statistics.median(t['cpu_optimized_event_seconds'] for t in trials),
        scope='normal-reset ordered actor phases 0..4; excludes shared market close, metrics, '
              'checkpoint I/O, imports and exports; not complete-cycle or long-run target acceptance')
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
