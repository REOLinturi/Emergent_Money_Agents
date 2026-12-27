"""Matched-state resident exchange-stage benchmark, not complete-cycle timing."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

from benchmark_basket_index_reuse import process_metadata
from emergent_money.agent_wave_probe import array_fields, native_binary_path, _worker_setup
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def clone(engine):
    return SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--actors', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--chunk', type=int, default=128)
    parser.add_argument('--threads', type=int, default=256)
    parser.add_argument('--blocks', type=int)
    args = parser.parse_args()
    if args.actors <= 0 or args.repeats <= 0:
        parser.error('actors and repeats must be positive')
    _worker_setup(8)
    process = process_metadata()
    native = _load_native_search_module()
    with AwakeGuard():
        source = load_checkpoint(args.checkpoint)
        if args.actors > source.config.population:
            parser.error('actors must not exceed population')
        agents = np.linspace(0, source.config.population-1, args.actors, dtype=np.int32)
        warm = ResidentBasketPopulation(source, blocks=args.blocks)
        warm.run_sessions(agents[:2])
        warm.exchange_totals()
        del warm
        panels = []
        for deal in (1, 2):
            prepared = clone(source)
            if deal == 2:
                runner = LegacyCycleRunner(prepared)
                for actor in agents:
                    runner._prepare_agent_for_consumption(int(actor))
            trials = []
            for repeat in range(args.repeats):
                oracle = clone(prepared)
                started = time.perf_counter()
                gpu = ResidentBasketPopulation(prepared, blocks=args.blocks)
                gpu.stream.synchronize()
                import_seconds = time.perf_counter()-started
                started = time.perf_counter()
                gpu.run_sessions(agents, deal_type=deal, attempt_chunk=args.chunk, threads=args.threads)
                totals = gpu.exchange_totals()
                exchange_seconds = time.perf_counter()-started
                started = time.perf_counter()
                actual = gpu.export_state()
                export_seconds = time.perf_counter()-started
                runner = LegacyCycleRunner(oracle)
                started = time.perf_counter()
                expected = native.run_phenomenon_session_stage(runner, deal,
                    agents, gpu.max_attempts)
                cpu_seconds = time.perf_counter()-started
                expected_arrays = dict(array_fields(oracle.state))
                for name, value in array_fields(actual):
                    np.testing.assert_array_equal(value, expected_arrays[name], err_msg=name)
                np.testing.assert_allclose(totals, expected, rtol=2e-14, atol=0)
                trials.append(dict(repeat=repeat, import_seconds=import_seconds,
                    gpu_exchange_seconds=exchange_seconds, export_seconds=export_seconds,
                    cpu_reference_exchange_seconds=cpu_seconds, totals=totals,
                    exact_all_state_arrays=True, **gpu.stats))
                print(json.dumps(dict(deal=deal, repeat=repeat, cpu_seconds=cpu_seconds,
                    gpu_seconds=exchange_seconds, import_seconds=import_seconds,
                    export_seconds=export_seconds, accepted=totals[1])), flush=True)
                session_hash = gpu.session.source_hash
                population_hash = gpu.kernel_hash
                stages_hash = gpu.stages_hash
                blocks = gpu.session.blocks
                del gpu
            med_gpu = statistics.median(t['gpu_exchange_seconds'] for t in trials)
            med_cpu = statistics.median(t['cpu_reference_exchange_seconds'] for t in trials)
            panels.append(dict(deal_type=deal, trials=trials,
                median_resident_exchange_seconds=med_gpu, median_cpu_reference_seconds=med_cpu,
                resident_exchange_speedup_vs_reference=med_cpu/med_gpu,
                median_inclusive_import_exchange_export_seconds=statistics.median(
                    t['import_seconds']+t['gpu_exchange_seconds']+t['export_seconds'] for t in trials)))
        import cupy as cp
        device = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        name = device['name']
        binary = native_binary_path()
        report = dict(checkpoint=str(Path(args.checkpoint).resolve()), cycle=source.cycle,
            population=source.config.population, goods=source.config.goods,
            friends=source.config.acquaintances, actors=args.actors, repeats=args.repeats,
            attempt_chunk=args.chunk, threads=args.threads, blocks=blocks, panels=panels,
            gpu_device=name.decode() if isinstance(name, bytes) else name,
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cupy_version=cp.__version__,
            native_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            session_kernel_sha256=session_hash, population_kernel_sha256=population_hash,
            stages_kernel_sha256=stages_hash,
            **process, scope='ordered authoritative exchange stages; native reference is untraced '
                'session-stage API, not optimized production cycles; no complete-cycle speedup claim')
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(dict(output=str(output))), flush=True)


if __name__ == '__main__':
    main()
