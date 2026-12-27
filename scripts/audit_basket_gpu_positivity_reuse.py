"""Read-only audit of positive proof reuse and its full local read sets."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from benchmark_basket_gpu_actor_graph import clone, compare
from emergent_money.agent_wave_probe import native_binary_path, _worker_setup
from emergent_money.basket_gpu_positivity_reuse_audit import PositivityReuseAuditPopulation
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',required=True)
    parser.add_argument('--actors',type=int,default=512)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.actors<1:
        parser.error('Positive actor count required')
    _worker_setup(8)
    os.environ['EM_NATIVE_BASKET_SEARCH']='optimized'
    native=_load_native_search_module()
    root=Path(__file__).resolve().parents[1]
    report=dict(status='running',panels=[],rayon_workers=8,
        scope='Untimed normal-reset actor prefixes. Fresh proof at every row; simulated bits never affect decisions.',
        read_set=['own_stock','own_sales','own_production','effective_need','base_limit',
                  'raw_base_need','own_level','elastic_need','aspiration_parameter'],
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        source_hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in (
            'src/emergent_money/basket_gpu_need_positivity_probe.py',
            'src/emergent_money/basket_gpu_positivity_reuse_audit.py',
            'scripts/audit_basket_gpu_positivity_reuse.py')})
    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    save()
    with AwakeGuard():
        try:
            for path in args.checkpoint:
                source=load_checkpoint(path)
                events=[(a,p) for a in range(min(args.actors,source.config.population)) for p in range(5)]
                oracle=clone(source,reset=True)
                native.run_basket_agent_events(oracle,events,score_lookahead=1,
                    target_cache=True,score_precision=32,packed_scores=True)
                gpu=PositivityReuseAuditPopulation(clone(source,reset=True),actor_batch=8)
                try:
                    gpu.run_actor_events(events)
                    compare(gpu.export_engine(),oracle)
                    counts=gpu.certificate_counts()
                    panel=dict(checkpoint=str(Path(path).resolve()),cycle=source.cycle,
                        population=source.config.population,goods=source.config.goods,
                        friends=source.config.acquaintances,actors=len(events)//5,
                        effective_config=asdict(source.config),counts=counts,
                        exact_all_arrays_counters_scalars_history=True,
                        session_sha256=gpu.experimental_session_sha256,
                        reusable_positive_fraction=counts['positive_reuse_hits']/counts['positive_proofs']
                            if counts['positive_proofs'] else 0.)
                    report['panels'].append(panel)
                    save()
                    print(json.dumps({k:v for k,v in panel.items() if k!='effective_config'}),flush=True)
                finally:
                    gpu.close_graphs()
                cp=gpu.cp
                del gpu,source,oracle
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
