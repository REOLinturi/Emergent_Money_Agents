"""Observe demand eligibility, cap and invalidation margins; not a speed trial."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from benchmark_basket_gpu_actor_graph import clone,compare
from emergent_money.agent_wave_probe import native_binary_path,_worker_setup
from emergent_money.basket_gpu_demand_headroom_audit import DemandHeadroomAuditPopulation,EDGES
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
    report=dict(status='running',panels=[],rayon_workers=8,histogram_edges=EDGES,
        histogram_convention='Left inclusive; bins [-inf,e0), [e0,e1), ..., [e8,+inf]. Quantity margins normalized by max(effective_need,0.5).',
        scope='Untimed normal-reset actor prefixes on exact observation delta. Instrumentation strips to unchanged executable source. No decisions changed.',
        private_error_scope='Counterfactual cap omission, not an implemented approximation. Four transported continuous legs valued at the larger of the two frozen private quotes per good; not GDP, realized production time or a full-state error bound.',
        private_error_limitations=[
            'Does not include f32 accounting roundoff, changed rejection/eligibility, later invalidations, price learning or path-dependent feedback.',
            'The TCE/10 comparison is a diagnostic of cap omission only, not permission to skip exact eligibility or an approximation acceptance gate.',
            'A selected numerical maximum is normally already cached. Its nonbinding cap does not show that a heavy row computation can be removed.',
        ],
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        source_hashes={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in (
            'src/emergent_money/basket_gpu_demand_headroom_audit.py',
            'src/emergent_money/basket_gpu_observation_delta_probe.py',
            'scripts/audit_basket_gpu_demand_headroom.py')})
    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        temp=args.output.with_suffix('.json.tmp')
        temp.write_text(json.dumps(report,indent=2),encoding='utf-8')
        temp.replace(args.output)
    save()
    with AwakeGuard():
        try:
            for path in args.checkpoint:
                source=load_checkpoint(path)
                assert source.config.active_acquaintances==source.config.acquaintances
                events=[(a,p) for a in range(min(args.actors,source.config.population)) for p in range(5)]
                oracle=clone(source,reset=True)
                native.run_basket_agent_events(oracle,events,score_lookahead=1,
                    target_cache=True,score_precision=32,packed_scores=True)
                gpu=DemandHeadroomAuditPopulation(clone(source,reset=True),actor_batch=8)
                try:
                    gpu.run_actor_events(events)
                    compare(gpu.export_engine(),oracle)
                    result=gpu.certificate_counts()
                    panel=dict(checkpoint=str(Path(path).resolve()),cycle=source.cycle,
                        population=source.config.population,goods=source.config.goods,
                        friends=source.config.acquaintances,actors=len(events)//5,
                        effective_config=asdict(source.config),audit=result,
                        exact_all_arrays_counters_scalars_history=True,
                        session_sha256=gpu.experimental_session_sha256)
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
