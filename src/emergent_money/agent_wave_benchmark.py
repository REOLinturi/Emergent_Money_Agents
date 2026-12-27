"""Repeated, matched-checkpoint timing for the isolated A/B score probes."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import statistics
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from .agent_wave_probe import COUNTERS, SEARCH_VARIANTS, _worker_setup, compare_states, health_checks, native_binary_path, run_probe_cycle
from .engine import SimulationEngine
from .long_run import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-from', required=True)
    parser.add_argument('--width', type=int, default=16)
    parser.add_argument('--ordered-widths', default='', help='Additional A lookahead widths in the same paired panel')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--include-gpu', action='store_true')
    parser.add_argument('--modes', default='sequential,ordered-scores,staggered-events,staggered-scores')
    parser.add_argument('--control-native', help='Earlier isolated event DLL for paired representation benchmarks')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.width <= 0 or args.repeats <= 0:
        parser.error('Positive width and repeat count required')
    try:
        ordered_widths = [int(value) for value in args.ordered_widths.split(',') if value]
    except ValueError:
        parser.error('Ordered widths must be comma-separated integers')
    if any(width <= 0 for width in ordered_widths) or len(ordered_widths) != len(set(ordered_widths)):
        parser.error('Additional ordered widths must be positive and unique')
    _worker_setup(int(os.environ.get('RAYON_NUM_THREADS', '8')))
    initial = load_checkpoint(args.resume_from)
    modes = args.modes.split(',')
    valid = {'sequential', 'ordered-scores', 'staggered-events', 'staggered-scores', 'ordered-gpu', 'staggered-gpu'} | SEARCH_VARIANTS.keys()
    if len(modes) != len(set(modes)) or any(mode not in valid for mode in modes):
        parser.error('Unknown or repeated benchmark mode')
    if 'sequential' not in modes:
        modes.insert(0, 'sequential')
    if any(mode.startswith('staggered-') for mode in modes) and 'staggered-events' not in modes:
        modes.append('staggered-events')
    if args.include_gpu:
        modes.extend(mode for mode in ('ordered-gpu', 'staggered-gpu') if mode not in modes)
        if 'staggered-events' not in modes:
            modes.append('staggered-events')
    extra_modes = {f'ordered-scores-w{width}': width for width in ordered_widths if width != args.width}
    modes.extend(extra_modes)
    control = None
    if args.control_native:
        path = Path(args.control_native).resolve()
        spec = importlib.util.spec_from_file_location('wave_control._legacy_native_search', path)
        control = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(control)
        if not hasattr(control, 'run_basket_agent_events'):
            parser.error('Control DLL must provide the event entrypoint')
        modes.insert(0, 'control')
    binary = native_binary_path()
    result = dict(args=vars(args), start_cycle=initial.cycle,
        population=initial.config.population, goods=initial.config.goods,
        acquaintances=initial.config.acquaintances,
        config=asdict(initial.config), rayon_threads=os.environ.get('RAYON_NUM_THREADS', '8'),
        native_path=str(binary), native_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        trials=[], medians={}, warmup='One complete cycle per mode, excluded',
        caveat='Serial publication in all modes; GPU scoring only when explicitly included.')
    if control is not None:
        result['control_native'] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for repetition in range(-1, args.repeats):
        engines = {}
        # Reverse every other pass to reduce temperature/order bias. Every
        # timed trial starts from the same state, not a different maturity.
        order = modes if repetition % 2 == 0 else list(reversed(modes))
        rows = {}
        for mode in order:
            engine = SimulationEngine(initial.config, initial.backend, copy.deepcopy(initial.state))
            engine.cycle = initial.cycle
            if mode == 'control':
                with patch('emergent_money.agent_wave_probe._load_native_search_module', lambda: control):
                    snapshot, stats = run_probe_cycle(engine, 'sequential', width=args.width)
            else:
                snapshot, stats = run_probe_cycle(engine,
                    'ordered-scores' if mode in extra_modes else mode,
                    width=extra_modes.get(mode, args.width))
            engines[mode] = engine
            rows[mode] = dict(mode=mode, repetition=repetition, stats=stats,
                scheduler_width=extra_modes.get(mode, args.width),
                accepted_trades=snapshot.accepted_trade_count, health=health_checks(engine))
        if repetition < 0:
            continue
        for mode in modes:
            oracle = ('staggered-events' if mode.startswith('staggered-')
                      else 'control' if control is not None else 'sequential')
            rows[mode]['comparison_oracle'] = oracle
            rows[mode]['state_comparison'] = compare_states(engines[oracle], engines[mode])
            rows[mode]['counter_mismatches'] = [name for name in COUNTERS
                if getattr(engines[oracle], name) != getattr(engines[mode], name)]
            result['trials'].append(rows[mode])
        print(json.dumps({mode: rows[mode]['stats']['cycle_seconds'] for mode in modes}), flush=True)
        destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    for mode in modes:
        timings = [trial['stats']['cycle_seconds'] for trial in result['trials'] if trial['mode'] == mode]
        result['medians'][mode] = statistics.median(timings)
    reference = result['medians']['control' if control is not None else 'sequential']
    result['speedups_vs_reference'] = {mode: reference / median for mode, median in result['medians'].items()}
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['medians']), flush=True)


if __name__ == '__main__':
    main()
