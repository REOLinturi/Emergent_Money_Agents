"""Paired read-only cycle aggregate timings against full-table diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, array_fields
from emergent_money.analytics import (_good_metric_arrays, _score_concentration_and_rare_share,
    compute_monetary_aggregates)
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def full_table_oracle(engine):
    arrays = _good_metric_arrays(engine.state, engine.backend)
    return tuple(value for name in ('monetary_score', 'value_weighted_monetary_score',
        'exchange_media_score') for value in _score_concentration_and_rare_share(
            arrays[name], arrays['is_rare']))


def state_hash(engine):
    digest = hashlib.sha256()
    for name, value in array_fields(engine.state):
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(value).view(np.uint8))
    return digest.hexdigest()


def save(destination, panels, status):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix+'.tmp')
    temporary.write_text(json.dumps(dict(panels=panels, status=status,
        scope='read-only CPU monetary aggregates only; no cycle/agent/GPU execution, '
            'source load, warmup or array hashing in timings'), indent=2), encoding='utf-8')
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--reference-source', type=Path,
        help='Explicit saved analytics source for matched previous compact-path timing')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error('repeats must be positive')
    _worker_setup(8)
    destination, panels = Path(args.output), []
    reference = None
    if args.reference_source:
        name = 'emergent_money._monetary_benchmark_reference'
        spec = importlib.util.spec_from_file_location(name, args.reference_source.resolve())
        reference = importlib.util.module_from_spec(spec)
        sys.modules[name] = reference
        spec.loader.exec_module(reference)
    save(destination, panels, 'running')
    with AwakeGuard():
        for path in args.checkpoint:
            engine = load_checkpoint(path)
            before = state_hash(engine)
            expected = full_table_oracle(engine)
            assert compute_monetary_aggregates(engine.state, engine.backend) == expected
            functions = dict(full_table=lambda: full_table_oracle(engine),
                cycle_aggregates=lambda: compute_monetary_aggregates(engine.state, engine.backend))
            if reference is not None:
                functions['previous_cycle_aggregates'] = lambda: reference.compute_monetary_aggregates(
                    engine.state, engine.backend)
                assert functions['previous_cycle_aggregates']() == expected
            panel = dict(checkpoint=str(Path(path).resolve()), cycle=engine.cycle,
                population=engine.config.population, goods=engine.config.goods,
                friends=engine.config.acquaintances, repeats=args.repeats,
                timings={name: [] for name in functions}, values=expected,
                analytics_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
                    'src/emergent_money/analytics.py').read_bytes()).hexdigest(),
                reference_source=str(args.reference_source.resolve()) if args.reference_source else None,
                reference_source_sha256=hashlib.sha256(args.reference_source.read_bytes()).hexdigest()
                    if args.reference_source else None)
            panels.append(panel)
            for repeat in range(args.repeats):
                order = list(functions) if repeat % 2 == 0 else list(reversed(functions))
                panel.setdefault('variant_order', []).append(order)
                for name in order:
                    start = time.perf_counter()
                    actual = functions[name]()
                    elapsed = time.perf_counter()-start
                    assert actual == expected, (name, actual, expected)
                    panel['timings'][name].append(elapsed)
                    print(json.dumps(dict(cycle=engine.cycle, population=engine.config.population,
                        friends=engine.config.acquaintances, repeat=repeat, variant=name,
                        seconds=elapsed, exact_six_aggregates=True)), flush=True)
                    panel['medians'] = {key: statistics.median(value)
                        for key, value in panel['timings'].items() if value}
                    save(destination, panels, 'running')
            assert before == state_hash(engine)
            panel['exact_six_aggregates_and_read_only'] = True
            save(destination, panels, 'running')
            del engine
    save(destination, panels, 'complete')


if __name__ == '__main__':
    main()
