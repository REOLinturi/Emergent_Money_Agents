"""Read-only count of actual source-budget queries; NOT a speed benchmark."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup,native_binary_path
from emergent_money.basket_gpu_exact_budget_probe import ExactBudgetBasketPopulation,exact_budget_source
from emergent_money.basket_gpu_session import specialize_session_source
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from benchmark_basket_gpu_actor_graph import clone,compare


class BudgetAuditPopulation(ExactBudgetBasketPopulation):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        path = Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu'
        source = exact_budget_source(path.read_text(encoding='utf-8'))
        anchor = '                if(source_budget[1]) budget=source_budget[0];'
        assert source.count(anchor)==1
        source = source.replace(anchor,
            '                atomicAdd((unsigned long long*)(source_budget+G+4)+(source_budget[1]?0:1),1ULL);\n'+anchor)
        anchor = 'initialize_source_budget(s.source_budget,G);\n            }\n        }'
        assert source.count(anchor)==1
        source = source.replace(anchor,
            'initialize_source_budget(s.source_budget,G);\n            }\n'
            '            atomicAdd((unsigned long long*)(s.source_budget+G+4)+(s.source_budget[1]?2:3),1ULL);\n'
            '        }')
        code = specialize_session_source(source,self.goods,self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel = self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
            self.session.scratch['trace'] = self.cp.zeros(
                (self.session._attempt_capacity+(self.goods+17)//10,10),self.cp.float64)
            flat = self.session.scratch['trace'].reshape(-1)
            first = self.max_attempts*10+self.goods+4
            self.budget_counts = flat[first:first+4].view(self.cp.uint64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',required=True)
    parser.add_argument('--actors',type=int,default=512)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.actors<=0: parser.error('Positive actor count required')
    _worker_setup(8)
    native = _load_native_search_module()
    report = dict(status='running',panels=[],rayon_workers=8,
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_budget_probe_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
            'src/emergent_money/basket_gpu_exact_budget_probe.py').read_bytes()).hexdigest(),
        scope='Normal-reset ordered prefixes, all goods/direct friends; observer atomic counts only. '
            'Compilation/load/import/parity-only export excluded; includes instrumentation overhead, '
            'NOT a speed benchmark, complete cycle or macro qualification.')
    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        tmp = args.output.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(report,indent=2),encoding='utf-8')
        tmp.replace(args.output)
    save()
    with AwakeGuard():
        try:
            for path in args.checkpoint:
                source = load_checkpoint(path)
                count = min(args.actors,source.config.population)
                events = [(a,p) for a in range(count) for p in range(5)]
                oracle = clone(source,reset=True)
                native.run_basket_agent_events(oracle,events,score_lookahead=1,
                    target_cache=True,score_precision=32,packed_scores=True)
                owner = BudgetAuditPopulation(clone(source,reset=True),actor_batch=8)
                owner.run_actor_events(events[:5])
                cp = owner.cp
                owner.close_graphs()
                del owner
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
                owner = BudgetAuditPopulation(clone(source,reset=True),actor_batch=8)
                owner.stream.synchronize()
                started = time.perf_counter()
                owner.run_actor_events(events)
                elapsed = time.perf_counter()-started
                compare(owner.export_engine(),oracle)
                with owner.stream:
                    counters = cp.asnumpy(owner.budget_counts).tolist()
                report['panels'].append(dict(checkpoint=str(Path(path).resolve()),cycle=source.cycle,
                    population=source.config.population,goods=source.config.goods,
                    friends=source.config.acquaintances,active_friends=source.config.active_acquaintances,
                    effective_config=asdict(source.config),actors=count,
                    queries_cached=counters[0],queries_original_sum=counters[1],
                    initialized_enabled=counters[2],initialized_disabled=counters[3],
                    instrumented_seconds=elapsed,proposed=oracle._proposed_trade_count,
                    accepted=oracle._accepted_trade_count,exact_all_arrays_counters_scalars_metadata=True,
                    session_sha256=owner.experimental_session_sha256))
                print(json.dumps(report['panels'][-1]),flush=True)
                owner.close_graphs()
                del owner,oracle
                gc.collect()
                cp.get_default_memory_pool().free_all_blocks()
                save()
            report['status']='complete'
        except BaseException as error:
            report.update(status='failed',failure=repr(error))
            save()
            raise
    save()


if __name__=='__main__': main()
