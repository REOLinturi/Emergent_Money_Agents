"""Count unchanged common-list mask updates; read-only observer, NOT timings."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.basket_gpu_common_update_gate_probe import CommonUpdateAuditPopulation
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from benchmark_basket_gpu_actor_graph import clone, compare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',required=True)
    parser.add_argument('--actors',type=int,default=512)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.actors<=0:
        parser.error('Positive actor count required')
    _worker_setup(8)
    os.environ['EM_NATIVE_BASKET_SEARCH']='optimized'
    native=_load_native_search_module()
    root=Path(__file__).resolve().parents[1]
    report=dict(status='running',panels=[],rayon_workers=8,
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        source_hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in (
            'scripts/audit_basket_gpu_common_updates.py',
            'src/emergent_money/basket_gpu_common_update_gate_probe.py',
            'src/emergent_money/basket_gpu_observation_sum_probe.py')},
        scope='Read-only common-update counters on retained combined sums; all original '
              'updates execute unconditionally. Normal-reset serial actor prefixes, all '
              'configured goods/contacts. Observer overhead is NOT speed evidence.')
    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        temporary=args.output.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report,indent=2),encoding='utf-8')
        temporary.replace(args.output)
    save()
    with AwakeGuard():
        try:
            for path in args.checkpoint:
                source=load_checkpoint(path)
                assert source.config.active_acquaintances==source.config.acquaintances
                count=min(args.actors,source.config.population)
                events=[(a,p) for a in range(count) for p in range(5)]
                oracle=clone(source,reset=True)
                native.run_basket_agent_events(oracle,events,score_lookahead=1,
                    target_cache=True,score_precision=32,packed_scores=True)
                owner=CommonUpdateAuditPopulation(clone(source,reset=True),actor_batch=8)
                cp=owner.cp
                try:
                    owner.stream.synchronize()
                    started=time.perf_counter()
                    owner.run_actor_events(events)
                    elapsed=time.perf_counter()-started
                    compare(owner.export_engine(),oracle)
                    with owner.stream:
                        total,changed=cp.asnumpy(owner.common_update_counts).tolist()
                    assert total==oracle._accepted_trade_count and 0<=changed<=total
                    panel=dict(checkpoint=str(Path(path).resolve()),cycle=source.cycle,
                        effective_config=asdict(source.config),actors=count,
                        counts=dict(total=total,changed=changed,unchanged=total-changed),
                        unchanged_fraction=(total-changed)/total if total else None,
                        instrumented_seconds=elapsed,proposed=oracle._proposed_trade_count,
                        accepted=oracle._accepted_trade_count,
                        exact_all_arrays_counters_scalars_history=True,
                        experimental_session_sha256=owner.experimental_session_sha256)
                    report['panels'].append(panel)
                    print(json.dumps(panel),flush=True)
                    save()
                finally:
                    owner.close_graphs()
                    del owner,oracle
                    gc.collect()
                    cp.get_default_memory_pool().free_all_blocks()
            report['status']='complete'
        except BaseException as error:
            report.update(status='failed',failure=repr(error))
            save()
            raise
    save()


if __name__=='__main__':
    main()
