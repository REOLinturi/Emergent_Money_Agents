"""Observe actual acceptance-fraction and sqrt use; NOT a speed benchmark."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from emergent_money.basket_gpu_session import specialize_session_source
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from benchmark_basket_gpu_actor_graph import clone, compare


COUNT_NAMES = ('target_computations', 'consumption_targets', 'breadth_divisions',
               'liquidity_sqrts', 'reserve_candidates', 'reserve_sqrts',
               'aspiration_candidates', 'surplus_without_contacts')


def audit_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Unexpected breadth-audit source anchor')
        source = source.replace(old, new)
    edit('    int G, F, history;', '    int G, F, history; unsigned long long* audit;')
    edit('observations,observation_valid,G,F,history};',
         'observations,observation_valid,G,F,history,(unsigned long long*)(trace+(long long)max_attempts*10)};')
    edit('        budget_sensitive[good]=0;',
         '        atomicAdd(audit,1ULL);\n        budget_sensitive[good]=0;')
    edit('        if(deal==2) {',
         '        if(deal==2) {\n            atomicAdd(audit+1,1ULL);')
    edit('        double breadth=known>0 ? (double)accepting/known : 0.;',
         '        atomicAdd(audit+(known>0?2:7),1ULL);\n'
         '        atomicAdd(audit+8+known,1ULL);\n'
         '        atomicAdd(audit+8+F+1+accepting,1ULL);\n'
         '        double breadth=known>0 ? (double)accepting/known : 0.;')
    edit('            double window=fmax(params[1]*(history>1?history:1),1.);',
         '            atomicAdd(audit+3,1ULL);\n'
         '            double window=fmax(params[1]*(history>1?history:1),1.);')
    edit('            double own=fmax((double)at(BASE,0,good)*(double)levels[0],.5);',
         '            atomicAdd(audit+4,1ULL);\n'
         '            double own=fmax((double)at(BASE,0,good)*(double)levels[0],.5);')
    edit('                double score=fmin(fmax((tce/accepting)*sqrt(breadth)*',
         '                atomicAdd(audit+5,1ULL);\n'
         '                double score=fmin(fmax((tce/accepting)*sqrt(breadth)*')
    edit('        double aspiration=params[2]>EPS ?',
         '        if(params[2]>EPS) atomicAdd(audit+6,1ULL);\n'
         '        double aspiration=params[2]>EPS ?')
    return source


class BreadthAuditPopulation(ActorGraphBasketPopulation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        path = Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu'
        code = specialize_session_source(audit_source(path.read_text(encoding='utf-8')),
                                         self.goods, self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        slots = len(COUNT_NAMES)+2*(self.friends+1)
        with self.stream:
            self.session.kernel = self.cp.RawKernel(code, 'basket_session',
                options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
                enable_cooperative_groups=True)
            self.session.scratch['trace'] = self.cp.zeros(
                (self.session._attempt_capacity+(slots+9)//10, 10), self.cp.float64)
            first = self.max_attempts*10
            self.counts = self.session.scratch['trace'].reshape(-1)[first:first+slots].view(self.cp.uint64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--actors', type=int, default=512)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.actors <= 0:
        parser.error('Positive actor count required')
    _worker_setup(8)
    native = _load_native_search_module()
    report = dict(status='running', panels=[], rayon_workers=8,
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Normal-reset ordered actor prefixes, all configured goods/direct contacts. '
              'Read-only atomic counters; instrumented seconds include observer overhead, '
              'NOT a speed benchmark, complete period or macro qualification.')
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
                count = min(args.actors, source.config.population)
                events = [(a, p) for a in range(count) for p in range(5)]
                oracle = clone(source, reset=True)
                native.run_basket_agent_events(oracle, events, score_lookahead=1,
                    target_cache=True, score_precision=32, packed_scores=True)
                owner = BreadthAuditPopulation(clone(source, reset=True), actor_batch=8)
                owner.run_actor_events(events[:5])
                cp = owner.cp
                owner.close_graphs()
                del owner
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
                owner = BreadthAuditPopulation(clone(source, reset=True), actor_batch=8)
                try:
                    owner.stream.synchronize()
                    started = time.perf_counter()
                    owner.run_actor_events(events)
                    elapsed = time.perf_counter()-started
                    compare(owner.export_engine(), oracle)
                    with owner.stream:
                        counts = cp.asnumpy(owner.counts).tolist()
                    n = len(COUNT_NAMES)
                    report['panels'].append(dict(checkpoint=str(Path(path).resolve()), cycle=source.cycle,
                        effective_config=asdict(source.config), actors=count,
                        counts=dict(zip(COUNT_NAMES, counts[:n])),
                        known_contacts_histogram=counts[n:n+owner.friends+1],
                        accepting_contacts_histogram=counts[n+owner.friends+1:],
                        instrumented_seconds=elapsed, proposed=oracle._proposed_trade_count,
                        accepted=oracle._accepted_trade_count,
                        exact_all_arrays_counters_scalars_history=True,
                        experimental_session_sha256=owner.experimental_session_sha256))
                    print(json.dumps(report['panels'][-1]), flush=True)
                    save()
                finally:
                    owner.close_graphs()
                    del owner, oracle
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
