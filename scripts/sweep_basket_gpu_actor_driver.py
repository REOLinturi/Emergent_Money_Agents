"""Paired exact device-actor orchestration trial, not economic scheduling."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

from emergent_money.agent_wave_probe import COUNTERS, _worker_setup, compare_states, native_binary_path
from emergent_money.basket_gpu_actor_driver import DeviceActorBasketPopulation
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from sweep_basket_gpu_launch import prepared, release_trial_memory


def save(path, panels, status):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(dict(status=status, panels=panels,
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        scope='normal-reset ordered ascending actor prefix, phases 0..4; exact all options/local '
            'observations/immediate commits; includes device dispatch timing markers but excludes '
            'cold compilation/imports/exports, common market close, metrics and checkpoint I/O; '
            'not complete-cycle, mature target or long-run qualification'), indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, action='append')
    parser.add_argument('--actors', type=int, default=128)
    parser.add_argument('--batches', default='1')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--threads', type=int, default=256, choices=(64, 128, 256))
    parser.add_argument('--max-dispatch-seconds', type=float, default=.25,
        help='Abort further trials if an observed launch interval exceeds this UI/watchdog margin')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    batches = list(dict.fromkeys(int(v) for v in args.batches.split(',')))
    if min(args.actors, args.repeats) <= 0 or any(not 1 <= v <= 8 for v in batches):
        parser.error('Positive actors/repeats and bounded actor batches 1..8 are required')
    if not 0 < args.max_dispatch_seconds <= .5:
        parser.error('Use an observed dispatch margin in (0, .5] seconds')
    _worker_setup(8)
    native = _load_native_search_module()
    panels = []
    save(args.output, panels, 'running')
    with AwakeGuard():
        for checkpoint in args.checkpoint:
            source = load_checkpoint(checkpoint)
            count = min(args.actors, source.config.population)
            events = [(a, phase) for a in range(count) for phase in range(5)]
            oracle = prepared(source)
            native.run_basket_agent_events(oracle, events, score_lookahead=1,
                target_cache=True, score_precision=32, packed_scores=True)
            variants = [('direct', None)]+[(f'device_batch{v}', v) for v in batches]
            panel = dict(checkpoint=str(Path(checkpoint).resolve()), cycle=source.cycle,
                population=source.config.population, goods=source.config.goods,
                friends=source.config.acquaintances, actors=count, repeats=args.repeats,
                threads=args.threads, timings={name: [] for name, _ in variants}, trials=[],
                source_hashes={}, variant_order=[], status='running')
            panels.append(panel)
            def make(batch):
                return (ResidentBasketPopulation(prepared(source)) if batch is None else
                    DeviceActorBasketPopulation(prepared(source), batch_actors=batch))
            for name, batch in variants:
                warm = make(batch)
                warm.run_actor_events(events[:5], threads=args.threads)
                cp = warm.cp
                warm.stream.synchronize()
                panel['source_hashes'][name] = dict(session=warm.session.source_hash,
                    driver=getattr(warm, 'driver_hash', None),
                    driver_inputs=getattr(warm, 'driver_source_hashes', None))
                del warm
                release_trial_memory(cp)
            for repeat in range(args.repeats):
                order = variants if repeat % 2 == 0 else list(reversed(variants))
                panel['variant_order'].append([name for name, _ in order])
                for name, batch in order:
                    owner = make(batch)
                    if batch is not None:
                        owner.driver.compile()
                    owner.stream.synchronize()
                    started = time.perf_counter()
                    owner.run_actor_events(events, threads=args.threads)
                    owner.stream.synchronize()
                    seconds = time.perf_counter()-started
                    actual = owner.export_engine()
                    assert not compare_states(actual, oracle)['mismatches']
                    assert all(getattr(actual, field) == getattr(oracle, field) for field in COUNTERS)
                    assert actual.cycle == oracle.cycle and actual.history == oracle.history
                    trial = dict(variant=name, repeat=repeat, seconds=seconds,
                        proposed=actual._proposed_trade_count, accepted=actual._accepted_trade_count,
                        exact_all_arrays_counters_metadata=True, stats=owner.stats)
                    panel['timings'][name].append(seconds)
                    panel['trials'].append(trial)
                    print(json.dumps({key: value for key, value in trial.items() if key != 'stats'}), flush=True)
                    duration = owner.stats.get('device_driver_max_kernel_seconds', 0.)
                    del owner, actual
                    release_trial_memory(cp)
                    panel['medians'] = {key: statistics.median(values)
                        for key, values in panel['timings'].items() if values}
                    save(args.output, panels, 'running')
                    if duration > args.max_dispatch_seconds:
                        panel.update(status='duration-limit', observed_dispatch_seconds=duration)
                        save(args.output, panels, 'duration-limit')
                        raise RuntimeError('Observed driver launch exceeded the declared margin; '
                            'do not increase the batch or assume later phases are faster')
            panel.update(status='complete', exact_all_arrays_counters_metadata=True)
            del source, oracle
            gc.collect()
            save(args.output, panels, 'running')
    save(args.output, panels, 'complete')


if __name__ == '__main__':
    main()
