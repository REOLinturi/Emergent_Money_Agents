"""Compare the protected optimized DLL with index reuse on matched normal cycles."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
from pathlib import Path

from benchmark_basket_production import timed_cycle
from emergent_money.agent_wave_probe import COUNTERS, compare_states, native_binary_path, _worker_setup
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def process_metadata():
    priority = None
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel.GetPriorityClass.restype = wintypes.DWORD
        priority = kernel.GetPriorityClass(kernel.GetCurrentProcess())
        if not priority:
            raise ctypes.WinError(ctypes.get_last_error())
    return dict(rayon_workers=8, windows_priority_class=priority)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--previous-native', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error('repeats must be positive')
    _worker_setup(8)
    process = process_metadata()
    candidate_path = native_binary_path()
    source_hash = hashlib.sha256(Path('native/legacy_search/src/lib.rs').read_bytes()).hexdigest()
    path = Path(args.previous_native).resolve()
    spec = importlib.util.spec_from_file_location('previous._legacy_native_search', path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    with AwakeGuard():
        source = load_checkpoint(args.checkpoint)
        os.environ.pop('EM_PROFILE_BASKET', None)
        timed_cycle(source, 'optimized', previous)
        timed_cycle(source, 'optimized')
        trials = []
        for repeat in range(args.repeats):
            modes = ('previous', 'candidate') if repeat % 2 == 0 else ('candidate', 'previous')
            completed = {name: timed_cycle(source, 'optimized', previous if name=='previous' else None)
                for name in modes}
            left, snapshot_left, seconds_left = completed['previous']
            right, snapshot_right, seconds_right = completed['candidate']
            mismatch = compare_states(left, right)['mismatches']
            if mismatch or snapshot_left != snapshot_right or any(
                    getattr(left, field) != getattr(right, field) for field in COUNTERS):
                raise AssertionError(f'Index reuse normal-cycle mismatch: {mismatch}')
            trial = dict(previous_optimized_seconds=seconds_left,
                candidate_optimized_seconds=seconds_right, complete_parity=True)
            trials.append(trial)
            print(json.dumps(dict(repeat=repeat, **trial)), flush=True)
        os.environ['EM_PROFILE_BASKET']='1'
        timed_cycle(source, 'optimized')
        os.environ.pop('EM_PROFILE_BASKET', None)
        report = dict(checkpoint=str(Path(args.checkpoint).resolve()), cycle=source.cycle,
            population=source.config.population, goods=source.config.goods,
            friends=source.config.acquaintances, trials=trials,
            previous_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
            candidate_native=str(candidate_path), source_sha256=source_hash,
            **process,
            incremental_speedup=statistics.median(t['previous_optimized_seconds'] for t in trials)/
                statistics.median(t['candidate_optimized_seconds'] for t in trials),
            scope='normal full engine.step, two optimized builds; no checkpoint/sample I/O; eight workers, Idle')
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(dict(output=str(output), speedup=report['incremental_speedup'])), flush=True)


if __name__ == '__main__':
    main()
