"""Bounded matched-state session benchmark, never a background economy run."""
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
from emergent_money.agent_wave_probe import native_binary_path, _worker_setup
from emergent_money.basket_gpu_session import FIELDS, ResidentBasketSession, capture_session
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def clone(source):
    return SimulationEngine(source.config, source.backend, copy.deepcopy(source.state))


def check_result(capture, result, oracle, trace, totals):
    expected = np.asarray(trace, np.float64).reshape(-1, 10)
    np.testing.assert_array_equal(result['trace'][:, :7], expected[:, :7])
    np.testing.assert_allclose(result['trace'][:, 7:], expected[:, 7:], rtol=2e-14, atol=0)
    live = np.concatenate(([True], capture['arrays']['ids'] >= 0))
    rows = capture['rows'][live]
    for field, name in enumerate(FIELDS):
        np.testing.assert_array_equal(result['local'][field, live], getattr(oracle.state, name)[rows],
            err_msg=name)
    for name, target in (('sold', 'friend_sold'), ('purchased', 'friend_purchased'),
                         ('activity', 'friend_activity')):
        np.testing.assert_array_equal(result[name], getattr(oracle.state, target)[capture['agent']])
    np.testing.assert_array_equal(result['times'][:, live], np.stack((
        oracle.state.purchase_times[rows], oracle.state.sales_times[rows])))
    np.testing.assert_array_equal(result['tce'], oracle.state.market.periodic_tce_cost)
    assert tuple(result['control'][:2]) == totals[:2]
    np.testing.assert_array_equal(result['totals'], totals[2:4])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--actors', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, default=256)
    parser.add_argument('--chunk', type=int, default=128)
    parser.add_argument('--rank-mode', choices=('unsorted', 'sorted'), default='unsorted')
    parser.add_argument('--blocks', type=int)
    parser.add_argument('--warp-rows', action='store_true')
    parser.add_argument('--reuse-workspace', action='store_true')
    args = parser.parse_args()
    if args.actors <= 0 or args.repeats <= 0:
        parser.error('actors and repeats must be positive')
    _worker_setup(8)
    process = process_metadata()
    native = _load_native_search_module()
    native_path = native_binary_path()
    source_hash = hashlib.sha256(Path('native/legacy_search/src/lib.rs').read_bytes()).hexdigest()
    if 'trace' not in (native.run_phenomenon_session_stage.__text_signature__ or ''):
        raise RuntimeError('Use the isolated traced-session build, not the protected production DLL')
    with AwakeGuard():
        source = load_checkpoint(args.checkpoint)
        # Warm both compilation and the CUDA context outside reported trials.
        warm = capture_session(source, 0, native)
        reusable = ResidentBasketSession(warm, rank_mode=args.rank_mode, blocks=args.blocks,
            warp_rows=args.warp_rows)
        reusable.run(attempt_chunk=args.chunk, threads=args.threads)
        panels = []
        for agent in np.linspace(0, source.config.population-1, args.actors, dtype=int):
            for deal in (1, 2):
                prepared = clone(source)
                if deal == 2:
                    LegacyCycleRunner(prepared)._prepare_agent_for_consumption(int(agent))
                trials = []
                for repeat in range(args.repeats):
                    started = time.perf_counter()
                    capture = capture_session(prepared, int(agent), native, deal_type=deal)
                    capture_seconds = time.perf_counter()-started
                    started = time.perf_counter()
                    gpu = reusable.reset(capture) if args.reuse_workspace else ResidentBasketSession(
                        capture, rank_mode=args.rank_mode, blocks=args.blocks, warp_rows=args.warp_rows)
                    initialization_seconds = time.perf_counter()-started
                    started = time.perf_counter()
                    result = gpu.run(attempt_chunk=args.chunk, threads=args.threads)
                    run_and_download_seconds = time.perf_counter()-started
                    oracle = clone(prepared)
                    trace = []
                    runner = LegacyCycleRunner(oracle)
                    started = time.perf_counter()
                    totals = native.run_phenomenon_session_stage(runner, deal,
                        np.array([agent], np.int32), capture['max_attempts'], trace=trace)
                    cpu_session_with_trace_seconds = time.perf_counter()-started
                    check_result(capture, result, oracle, trace, totals)
                    trials.append(dict(capture_seconds=capture_seconds,
                        gpu_initialization_seconds=initialization_seconds,
                        gpu_run_and_download_seconds=run_and_download_seconds,
                        cpu_reference_session_with_trace_seconds=cpu_session_with_trace_seconds,
                        attempts=int(result['control'][0]), accepted=int(result['control'][1]),
                        exact_decisions_and_local_fields=True, **gpu.stats))
                panel = dict(agent=int(agent), deal_type=deal, trials=trials,
                    median_gpu_run_seconds=statistics.median(t['gpu_run_and_download_seconds'] for t in trials),
                    median_gpu_total_seconds=statistics.median(t['capture_seconds']+
                        t['gpu_initialization_seconds']+t['gpu_run_and_download_seconds'] for t in trials),
                    median_cpu_oracle_seconds=statistics.median(t['cpu_reference_session_with_trace_seconds'] for t in trials))
                panels.append(panel)
                print(json.dumps({k:v for k,v in panel.items() if k!='trials'}), flush=True)
        properties = gpu.cp.cuda.runtime.getDeviceProperties(gpu.cp.cuda.runtime.getDevice())
        name = properties['name']
        report = dict(checkpoint=str(Path(args.checkpoint).resolve()), cycle=source.cycle,
            population=source.config.population, goods=source.config.goods,
            friends=source.config.acquaintances, threads=args.threads, attempt_chunk=args.chunk,
            rank_mode=args.rank_mode,
            reuse_workspace=args.reuse_workspace,
            blocks=gpu.blocks, warp_rows=gpu.warp_rows,
            panels=panels, kernel_sha256=gpu.source_hash,
            native_file=str(native_path),
            native_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
            source_sha256=source_hash, **process,
            gpu_device=name.decode() if isinstance(name, bytes) else name,
            cuda_runtime_version=gpu.cp.cuda.runtime.runtimeGetVersion(),
            cuda_driver_version=gpu.cp.cuda.runtime.driverGetVersion(),
            cupy_version=gpu.cp.__version__, resident_key_bytes=gpu.search.keys.nbytes,
            resident_arena_bytes=gpu.input_arena.nbytes,
            scope='one-actor sessions including local commits; CPU oracle is not optimized normal-cycle time; '
                'no engine publication, registration or complete-cycle speedup claim')
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(dict(output=str(path))), flush=True)


if __name__ == '__main__':
    main()
