"""Audit live dependencies on retained ordered actor prefixes; no timing claim."""
import argparse
import gc
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.basket_gpu_live_refresh_audit import LiveRefreshAuditPopulation, audit_result
from emergent_money.basket_gpu_observation_delta_probe import ObservationDeltaAuditPopulation
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from benchmark_basket_gpu_actor_graph import clone, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--actors', type=int, default=512)
    parser.add_argument('--observation-delta', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.actors < 1:
        parser.error('Positive actor count required')
    _worker_setup(8)
    native = _load_native_search_module()
    report = dict(status='running', panels=[], rayon_workers=8,
        observation_delta=args.observation_delta,
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Read-only counters/snapshots on normal-reset prefixes. Same-target outputs '
        'do not certify unchanged canonical winners or permit stale demand. No performance, '
        'whole-period, reporting/checkpoint or multi-seed economic qualification.')

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
        temporary.replace(args.output)

    save()
    with AwakeGuard():
        try:
            for path in args.checkpoint:
                source = load_checkpoint(path)
                assert source.config.active_acquaintances == source.config.acquaintances
                actors = min(args.actors, source.config.population)
                events = [(a, p) for a in range(actors) for p in range(5)]
                oracle = clone(source, reset=True)
                native.run_basket_agent_events(oracle, events, score_lookahead=1,
                    target_cache=True, score_precision=32, packed_scores=True)
                cls = ObservationDeltaAuditPopulation if args.observation_delta else LiveRefreshAuditPopulation
                owner = cls(clone(source, reset=True), actor_batch=8)
                cp = owner.cp
                try:
                    owner.run_actor_events(events)
                    compare(owner.export_engine(), oracle)
                    with owner.stream:
                        counts = cp.asnumpy(owner.delta_counts if args.observation_delta else owner.refresh_counts).tolist()
                    if args.observation_delta:
                        commits, available, hits, scans = counts
                        assert hits <= available <= commits <= oracle._accepted_trade_count
                        detail = dict(surplus_commits=commits, valid_observation_updates=available,
                            certified_updates=hits, full_observation_scans=scans)
                    else:
                        detail = audit_result(counts, owner.session.blocks)
                    panel = dict(checkpoint=str(Path(path).resolve()), cycle=source.cycle,
                        effective_config=asdict(source.config), actors=actors,
                        proposed=oracle._proposed_trade_count, accepted=oracle._accepted_trade_count,
                        exact_all_arrays_counters_scalars_history=True,
                        experimental_session_sha256=owner.experimental_session_sha256,
                        **detail)
                    report['panels'].append(panel)
                    save()
                    print(json.dumps({k: v for k, v in panel.items() if k != 'effective_config'}), flush=True)
                finally:
                    owner.stream.synchronize()
                    owner.close_graphs()
                    del owner, oracle, source
                    gc.collect()
                    cp.get_default_memory_pool().free_all_blocks()
            report['status'] = 'complete'
        except BaseException as error:
            report.update(status='failed', failure=repr(error))
            save()
            raise
    save()


if __name__ == '__main__':
    main()
