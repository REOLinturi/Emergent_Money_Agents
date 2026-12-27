"""Matched-state normal-cycle and bounded resident-GPU acceptance experiment.

No background run is started. GPU eligibility is not a complete cycle backend.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from emergent_money.agent_wave_probe import (
    COUNTERS, compare_states, health_checks, native_binary_path, _worker_setup,
)
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint


def clone(engine):
    result = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    result.cycle, result.history = engine.cycle, list(engine.history)
    return result


def timed_cycle(source, mode, control=None):
    engine = clone(source)
    os.environ['EM_NATIVE_BASKET_SEARCH'] = mode
    with ExitStack() as stack:
        if control is not None:
            for module in ('legacy_cycle_native', 'legacy_search_backend'):
                stack.enter_context(patch(f'emergent_money.{module}._load_native_search_module',
                    lambda: control))
        started = time.perf_counter()
        snapshot = engine.step()
        elapsed = time.perf_counter() - started
    return engine, snapshot, elapsed


def gpu_probe(source, count=8, queries=100):
    from emergent_money.basket_gpu_resident import GpuResidentBasket, numpy_first_eligible
    native = _load_native_search_module()
    # Compile/warm CUDA before timing. All measured results still include init.
    first = native.probe_basket_workspace(source, 0)
    warm = GpuResidentBasket(first['packed'], first['goods'], first['friends'])
    warm.first_eligible(first['own'], first['supply'], first['accept'])
    panels = []
    for agent in np.linspace(0, source.config.population - 1, count, dtype=int):
        started = time.perf_counter()
        data = native.probe_basket_workspace(source, int(agent), include_rankings=True)
        cpu_capture_rank_seconds = time.perf_counter() - started
        started = time.perf_counter()
        inputs = native.probe_basket_workspace(source, int(agent))
        capture_seconds = time.perf_counter() - started
        started = time.perf_counter()
        gpu = GpuResidentBasket(inputs['packed'], inputs['goods'], inputs['friends'])
        init_seconds = time.perf_counter() - started
        expected = numpy_first_eligible(data['offsets'], data['keys'], data['goods'], data['friends'],
            data['own'], data['supply'], data['accept'])
        parity = True
        started = time.perf_counter()
        for _ in range(queries):
            actual = gpu.first_eligible(data['own'], data['supply'], data['accept'])
            parity &= bool(np.array_equal(expected, actual))
        query_seconds = (time.perf_counter() - started) / queries
        panels.append(dict(agent=int(agent), cpu_capture_and_full_rank_seconds=cpu_capture_rank_seconds,
            cpu_capture_seconds=capture_seconds, gpu_init_seconds=init_seconds,
            gpu_query_seconds=query_seconds, all_keys_match=parity,
            positive_keys=int(data['keys'].size), full_rank_return_bytes=data['keys'].nbytes,
            **gpu.metadata))
        if not parity:
            raise AssertionError('GPU necessary-eligibility mismatch')
    return dict(scope='isolated necessary eligibility, no final quantities/commit; not a cycle speedup',
        queries_per_actor=queries, actors=panels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--control-native', help='Protected earlier DLL for ordinary-cycle parity')
    args = parser.parse_args()
    _worker_setup(args.workers)
    priority = None
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel.GetPriorityClass.restype = wintypes.DWORD
        priority = kernel.GetPriorityClass(kernel.GetCurrentProcess())
    if args.repeats <= 0:
        parser.error('repeats must be positive')
    os.environ.pop('EM_PROFILE_BASKET', None)
    source = load_checkpoint(args.checkpoint)
    file = native_binary_path()
    control, control_identity = None, None
    if args.control_native:
        control_path = Path(args.control_native).resolve()
        spec = importlib.util.spec_from_file_location('basket_control._legacy_native_search', control_path)
        control = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(control)
        if not hasattr(control, 'run_exact_cycle'):
            raise ValueError('Control must provide the ordinary cycle entrypoint')
        control_identity = dict(path=str(control_path),
            sha256=hashlib.sha256(control_path.read_bytes()).hexdigest())
    # Warm both modes on clones, never advancing the authoritative checkpoint.
    timed_cycle(source, 'reference', control)
    timed_cycle(source, 'optimized')
    trials, checks = [], []
    for repeat in range(args.repeats):
        modes = ('reference', 'optimized') if repeat % 2 == 0 else ('optimized', 'reference')
        completed = {mode: timed_cycle(source, mode, control if mode == 'reference' else None)
                     for mode in modes}
        left, ls, lt = completed['reference']
        right, rs, rt = completed['optimized']
        check = dict(arrays=compare_states(left, right), snapshots_equal=ls == rs,
            counters_equal=all(getattr(left, field) == getattr(right, field) for field in COUNTERS),
            health=health_checks(right))
        trials.append(dict(reference_seconds=lt, optimized_seconds=rt))
        checks.append(check)
        print(json.dumps(dict(repeat=repeat, **trials[-1], parity=not check['arrays']['mismatches'])), flush=True)
        if check['arrays']['mismatches'] or not check['snapshots_equal'] or not check['counters_equal']:
            raise AssertionError('Normal cycle parity failed')
    result = dict(checkpoint=str(Path(args.checkpoint).resolve()), cycle=source.cycle,
        config=asdict(source.config), native_path=str(file),
        native_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path('native/legacy_search/src/lib.rs').read_bytes()).hexdigest(),
        rayon_workers=args.workers, windows_priority_class=priority, control_native=control_identity,
        trials=trials, checks=checks,
        measurement='normal engine.step: full cycle/finalization/snapshot; excludes clone/load and artifact I/O')
    result['median_speedup'] = (statistics.median(t['reference_seconds'] for t in trials)
                                / statistics.median(t['optimized_seconds'] for t in trials))
    if args.profile:
        os.environ['EM_PROFILE_BASKET'] = '1'
        print('PROFILE optimized:', flush=True)
        timed_cycle(source, 'optimized')
        os.environ.pop('EM_PROFILE_BASKET', None)
    if args.gpu:
        result['gpu'] = gpu_probe(source)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(output=str(path), speedup=result['median_speedup'])), flush=True)


if __name__ == '__main__':
    main()
