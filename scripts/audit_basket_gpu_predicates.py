"""Live unsorted candidate rejection densities, with a Rust state gate."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from emergent_money.agent_wave_probe import COUNTERS, _worker_setup, compare_states
from emergent_money.basket_gpu_predicate_audit import COUNT_NAMES, PredicateAuditPopulation
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from sweep_basket_gpu_launch import prepared, release_trial_memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--actors', type=int, default=512)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.actors <= 0:
        parser.error('actors must be positive')
    _worker_setup(8)
    native = _load_native_search_module()
    panels = []
    with AwakeGuard():
        for path in args.checkpoint:
            source = load_checkpoint(path)
            actors = min(args.actors, source.config.population)
            events = [(a, p) for a in range(actors) for p in range(5)]
            oracle = prepared(source)
            native.run_basket_agent_events(oracle, events, score_lookahead=1,
                target_cache=True, score_precision=32, packed_scores=True)
            gpu = PredicateAuditPopulation(prepared(source))
            gpu.run_actor_events(events)
            actual = gpu.export_engine()
            assert not compare_states(actual, oracle)['mismatches']
            assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
            assert actual.cycle == oracle.cycle and actual.history == oracle.history
            with gpu.stream:
                counts = gpu.cp.asnumpy(gpu.session.predicate_audit_counts)
            assert (counts[:, 0] == counts[:, 1:5].sum(axis=1)).all()
            assert (counts[:, 3:5].sum(axis=1) == counts[:, 6:8].sum(axis=1)).all()
            panel = dict(checkpoint=str(Path(path).resolve()), cycle=source.cycle,
                population=source.config.population, goods=source.config.goods,
                friends=source.config.acquaintances, actors=actors,
                counts={str(deal): dict(zip(COUNT_NAMES, map(int, counts[deal-1]))) for deal in (1, 2)},
                proposed=actual._proposed_trade_count, accepted=actual._accepted_trade_count,
                exact_all_arrays_counters_metadata=True, normal_source_sha256=gpu.session.source_hash,
                instrumented_source_sha256=gpu.session.predicate_audit_sha256)
            panels.append(panel)
            print(json.dumps(panel), flush=True)
            cp = gpu.cp
            del gpu, actual, oracle, source
            gc.collect(); release_trial_memory(cp)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(panels=panels,
        scope='read-only live predicate counts in a normal-reset ordered actor prefix; '
            'both predicates loaded for every visited common candidate; diagnostic overhead; '
            'no performance/complete-cycle claim'), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
