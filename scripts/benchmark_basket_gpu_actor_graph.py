"""Paired normal/complete-actor graph trials, with an independent Rust oracle."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import COUNTERS, compare_states, native_binary_path, _worker_setup
from emergent_money.basket_gpu_actor_graph_probe import ActorGraphBasketPopulation, CONTROL_SOURCE
from emergent_money.basket_gpu_score_reuse_probe import (ScoreReuseBasketPopulation,
    GuardedScoreReuseBasketPopulation, REUSE_SOURCE)
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_exact_budget_probe import ExactBudgetBasketPopulation
from emergent_money.basket_gpu_breadth_probe import BreadthTableBasketPopulation
from emergent_money.basket_gpu_observation_sum_probe import (ObservationSumBasketPopulation,
    SkipConsumptionObservationPopulation,CombinedObservationSumPopulation)
from emergent_money.basket_gpu_observation_fused_probe import FusedObservationBasketPopulation
from emergent_money.basket_gpu_common_update_gate_probe import CommonUpdateGateBasketPopulation
from emergent_money.basket_gpu_accepted_commit_probe import AcceptedCommitBasketPopulation
from emergent_money.basket_gpu_live_bounds_probe import LiveBoundsBasketPopulation
from emergent_money.basket_gpu_frontier_certificate_probe import FrontierCertificateBasketPopulation
from emergent_money.basket_gpu_empty_consumption_probe import (EmptyConsumptionBasketPopulation,
    FusedEmptyConsumptionBasketPopulation,ScreenedConsumptionBasketPopulation)
from emergent_money.basket_gpu_observation_delta_probe import ObservationDeltaBasketPopulation
from emergent_money.basket_gpu_single_cta_probe import SingleCtaBasketPopulation
from emergent_money.basket_gpu_warp_team_probe import WarpTeamBasketPopulation
from emergent_money.basket_gpu_need_positivity_probe import NeedPositivityBasketPopulation
from emergent_money.basket_gpu_positive_proof_probe import PositiveProofBasketPopulation
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard


def clone(source, *, reset=False):
    result = SimulationEngine(source.config, source.backend, copy.deepcopy(source.state))
    result.cycle, result.history = source.cycle, copy.deepcopy(source.history)
    for name in COUNTERS:
        setattr(result,name,getattr(source,name))
    if reset:
        LegacyCycleRunner(result)._reset_cycle_state()
    return result


def memory(cp):
    free,total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    return dict(runtime_free=free,runtime_total=total,pool_used=pool.used_bytes(),pool_cached=pool.free_bytes())


def compare(actual,oracle):
    differences = compare_states(actual,oracle)['mismatches']
    assert not differences, differences
    assert all(getattr(actual,n) == getattr(oracle,n) for n in COUNTERS)
    assert actual.history == oracle.history and actual.cycle == oracle.cycle
    for name in (
        'price_average','total_cost_of_tce_in_time','total_cost_of_spoilage_in_time','total_stock_previous','losers'):
        assert getattr(actual.state.market,name) == getattr(oracle.state.market,name), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',required=True)
    parser.add_argument('--actors',type=int,default=512)
    parser.add_argument('--cycles',type=int,default=0,help='0: reset actor prefix; positive: complete cycles with normal reports')
    parser.add_argument('--batches',default='1,4,8')
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--score-reuse',action='store_true',
        help='Pair one unchanged actor-graph batch against the same batch with exact score reuse')
    parser.add_argument('--reuse-mode',choices=['conditional','guarded'],default='conditional')
    parser.add_argument('--exact-budget',action='store_true',
        help='Pair one unchanged actor graph against guarded exact source-budget memoization')
    parser.add_argument('--breadth-table',action='store_true',
        help='Pair one unchanged actor graph against exact per-session acceptance fractions/roots')
    parser.add_argument('--observation-mode',choices=['guarded','skip-consumption','combined','fused'],
        help='Pair isolated observations against actor graph; fused mode uses retained combined control')
    parser.add_argument('--common-update-gate',action='store_true',
        help='Pair retained combined sums against unchanged-mask common-list update gating')
    parser.add_argument('--accepted-commit',action='store_true',
        help='Pair retained combined sums against accepted-only warp arithmetic')
    parser.add_argument('--live-bounds',action='store_true',
        help='Pair retained combined sums against selected-dyad live-bound staging')
    parser.add_argument('--frontier-certificate',action='store_true',
        help='Pair retained combined sums against exact eligible-frontier scan omission')
    parser.add_argument('--empty-consumption',action='store_true',
        help='Pair retained combined sums against certified fulfilled-need score omission')
    parser.add_argument('--observation-delta',action='store_true',
        help='Pair retained combined sums against guarded exact single-contact sum updates')
    parser.add_argument('--single-cta',action='store_true',
        help='Pair retained combined sums against one CTA with independent exact warp rows')
    parser.add_argument('--single-cta-threads',type=int,choices=[256,512],default=256)
    parser.add_argument('--warp-team',action='store_true',
        help='Pair retained combined sums against resource-checked cooperative exact warp rows')
    parser.add_argument('--warp-team-blocks',type=int,default=64)
    parser.add_argument('--warp-team-threads',type=int,choices=[64,128,256],default=64)
    parser.add_argument('--need-positivity',action='store_true',
        help='Pair retained combined sums against certified-positive row demand with exact selected quantities')
    parser.add_argument('--need-positivity-mode',choices=['replicated','warp','leader'],default='replicated')
    parser.add_argument('--need-positivity-cache-observations',action='store_true')
    parser.add_argument('--need-positivity-parallel-selected',action='store_true')
    parser.add_argument('--positive-proof',action='store_true',
        help='Pair exact sufficient positive-proof cache against the explicit retained control')
    parser.add_argument('--positive-proof-control',choices=['delta','combined','positivity'],default='delta')
    parser.add_argument('--consumption-guard',choices=['separate','fused'],default='separate')
    parser.add_argument('--consumption-scope',choices=['rows','rows-and-offers'],default='rows')
    parser.add_argument('--checkpoint-dir',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    batches = list(dict.fromkeys(int(v) for v in args.batches.split(',')))
    if min(args.actors,args.repeats,*batches) <= 0 or max(batches) > 8 or args.cycles < 0:
        parser.error('Positive actor/repeat counts and bounded batches (1..8) required')
    if args.checkpoint_dir and not args.cycles:
        parser.error('Checkpoint I/O applies to complete cycles only')
    if args.single_cta_threads != 256 and not args.single_cta:
        parser.error('Explicit single-CTA width applies to that trial only')
    if (not 2 <= args.warp_team_blocks <= 100 or
            (not args.warp_team and (args.warp_team_blocks != 64 or args.warp_team_threads != 64))):
        parser.error('Explicit warp-team geometry applies to that bounded trial only')
    if not args.need_positivity and (args.need_positivity_mode != 'replicated' or args.need_positivity_cache_observations or args.need_positivity_parallel_selected):
        parser.error('Positivity predicate mode applies to that independent trial only')
    if args.positive_proof_control!='delta' and not args.positive_proof:
        parser.error('Proof control applies only to the independent positive-proof trial')
    if args.consumption_guard!='separate' and not args.empty_consumption:
        parser.error('Consumption guard applies only to empty-consumption trial')
    if args.consumption_scope!='rows' and (not args.empty_consumption or args.consumption_guard!='fused'):
        parser.error('Offer screening requires fused empty-consumption trial')
    paired = args.score_reuse or args.exact_budget or args.breadth_table or bool(args.observation_mode) or args.common_update_gate or args.accepted_commit or args.live_bounds or args.frontier_certificate or args.empty_consumption or args.observation_delta or args.single_cta or args.warp_team or args.need_positivity or args.positive_proof
    if paired and len(batches) != 1:
        parser.error('Paired computational controls require exactly one batch geometry')
    if sum((args.score_reuse,args.exact_budget,args.breadth_table,bool(args.observation_mode),args.common_update_gate,args.accepted_commit,args.live_bounds,args.frontier_certificate,args.empty_consumption,args.observation_delta,args.single_cta,args.warp_team,args.need_positivity,args.positive_proof))>1:
        parser.error('Test computational candidates independently, not stacked')
    _worker_setup(8)
    os.environ['EM_NATIVE_BASKET_SEARCH'] = 'optimized'
    native = _load_native_search_module()
    root = Path(__file__).resolve().parents[1]
    report = dict(status='running',panels=[],rayon_workers=8,
        cycles=args.cycles,actors=args.actors,repeats=args.repeats,batches=batches,
        score_reuse_pair=args.score_reuse,
        exact_budget_pair=args.exact_budget,
        breadth_table_pair=args.breadth_table,
        observation_mode=args.observation_mode,
        common_update_gate=args.common_update_gate,
        accepted_commit=args.accepted_commit,
        live_bounds=args.live_bounds,
        frontier_certificate=args.frontier_certificate,
        empty_consumption=args.empty_consumption,
        observation_delta=args.observation_delta,
        single_cta=args.single_cta,
        single_cta_threads=args.single_cta_threads if args.single_cta else None,
        warp_team=args.warp_team,
        warp_team_blocks=args.warp_team_blocks if args.warp_team else None,
        warp_team_threads=args.warp_team_threads if args.warp_team else None,
        need_positivity=args.need_positivity,
        need_positivity_mode=args.need_positivity_mode if args.need_positivity else None,
        need_positivity_cache_observations=args.need_positivity_cache_observations if args.need_positivity else None,
        need_positivity_parallel_selected=args.need_positivity_parallel_selected if args.need_positivity else None,
        positive_proof=args.positive_proof,
        positive_proof_control=args.positive_proof_control if args.positive_proof else None,
        consumption_guard=args.consumption_guard if args.empty_consumption else None,
        consumption_scope=args.consumption_scope if args.empty_consumption else None,
        control_observation_mode='combined' if args.observation_mode=='fused' or args.common_update_gate or args.accepted_commit or args.live_bounds or args.frontier_certificate or args.empty_consumption or args.observation_delta or args.single_cta or args.warp_team or args.need_positivity else None,
        reuse_mode=args.reuse_mode if args.score_reuse else None,
        native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256(CONTROL_SOURCE.encode()).hexdigest(),
        source_hashes={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in (
            'src/emergent_money/basket_gpu_population.py',
            'src/emergent_money/basket_gpu_actor_graph_probe.py',
            'src/emergent_money/basket_gpu_score_reuse_probe.py',
            'src/emergent_money/basket_gpu_exact_budget_probe.py',
            'src/emergent_money/basket_gpu_breadth_probe.py',
            'src/emergent_money/basket_gpu_observation_sum_probe.py',
            'src/emergent_money/basket_gpu_observation_fused_probe.py',
            'src/emergent_money/basket_gpu_common_update_gate_probe.py',
            'src/emergent_money/basket_gpu_accepted_commit_probe.py',
            'src/emergent_money/basket_gpu_live_bounds_probe.py',
            'src/emergent_money/basket_gpu_frontier_certificate_probe.py',
            'src/emergent_money/basket_gpu_empty_consumption_probe.py',
            'src/emergent_money/basket_gpu_observation_delta_probe.py',
            'src/emergent_money/basket_gpu_single_cta_probe.py',
            'src/emergent_money/basket_gpu_warp_team_probe.py',
            'src/emergent_money/basket_gpu_need_positivity_probe.py',
            'src/emergent_money/basket_gpu_positive_proof_probe.py',
            'src/emergent_money/cuda_conditional_graph_probe.py',
            'scripts/benchmark_basket_gpu_actor_graph.py')},
        scope=('Complete warmed cycles with normal metrics/history; final checkpoint I/O if requested. '
               if args.cycles else 'Normal-reset serial actor prefix only; no reports or checkpoint I/O. ')+
            'First graph preparation INCLUDED and separately recorded; '
            'excludes load, clone/import, compilation and parity-only exports. '
            'All configured goods/friends active, no macro/long-run acceptance or speed forecast.')
    if args.score_reuse:
        report['reuse_helper_sha256'] = hashlib.sha256(REUSE_SOURCE.encode()).hexdigest()
    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        temporary = args.output.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report,indent=2),encoding='utf-8')
        temporary.replace(args.output)
    def make(source,batch):
        if args.positive_proof:
            cls=PositiveProofBasketPopulation if batch else {
                'delta':ObservationDeltaBasketPopulation,'combined':CombinedObservationSumPopulation,
                'positivity':NeedPositivityBasketPopulation}[args.positive_proof_control]
            options={'predicate_mode':'warp','parallel_selected':True} if not batch and args.positive_proof_control=='positivity' else {}
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0],**options)
        if args.need_positivity:
            cls=NeedPositivityBasketPopulation if batch else CombinedObservationSumPopulation
            options={'predicate_mode':args.need_positivity_mode,
                'cache_observations':args.need_positivity_cache_observations,
                'parallel_selected':args.need_positivity_parallel_selected} if batch else {}
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0],**options)
        if args.warp_team:
            cls=WarpTeamBasketPopulation if batch else CombinedObservationSumPopulation
            options={'team_blocks':args.warp_team_blocks,'team_threads':args.warp_team_threads} if batch else {}
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0],**options)
        if args.single_cta:
            cls=SingleCtaBasketPopulation if batch else CombinedObservationSumPopulation
            options={'single_cta_threads':args.single_cta_threads} if batch else {}
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0],**options)
        if args.observation_delta:
            cls=ObservationDeltaBasketPopulation if batch else CombinedObservationSumPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.empty_consumption:
            trial_cls=FusedEmptyConsumptionBasketPopulation if args.consumption_guard=='fused' else EmptyConsumptionBasketPopulation
            if args.consumption_scope=='rows-and-offers':trial_cls=ScreenedConsumptionBasketPopulation
            cls=trial_cls if batch else CombinedObservationSumPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.frontier_certificate:
            cls=FrontierCertificateBasketPopulation if batch else CombinedObservationSumPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.live_bounds:
            cls=LiveBoundsBasketPopulation if batch else CombinedObservationSumPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.accepted_commit:
            cls=AcceptedCommitBasketPopulation if batch else CombinedObservationSumPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.common_update_gate:
            cls=CommonUpdateGateBasketPopulation if batch else CombinedObservationSumPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.observation_mode:
            if args.observation_mode=='fused':
                cls=FusedObservationBasketPopulation if batch else CombinedObservationSumPopulation
                return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
            cls={'guarded':ObservationSumBasketPopulation,
                 'skip-consumption':SkipConsumptionObservationPopulation,
                 'combined':CombinedObservationSumPopulation}[args.observation_mode] if batch else ActorGraphBasketPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.breadth_table:
            cls = BreadthTableBasketPopulation if batch else ActorGraphBasketPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.exact_budget:
            cls = ExactBudgetBasketPopulation if batch else ActorGraphBasketPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        if args.score_reuse:
            reuse_cls = GuardedScoreReuseBasketPopulation if args.reuse_mode == 'guarded' else ScoreReuseBasketPopulation
            cls = reuse_cls if batch else ActorGraphBasketPopulation
            return cls(clone(source,reset=not args.cycles),actor_batch=batch or batches[0])
        return (ActorGraphBasketPopulation(clone(source,reset=not args.cycles),actor_batch=batch)
                if batch else ResidentBasketPopulation(clone(source,reset=not args.cycles)))
    def release(owner):
        cp = owner.cp
        owner.stream.synchronize()
        if isinstance(owner,ActorGraphBasketPopulation):
            owner.close_graphs()
        return cp
    save()
    with AwakeGuard():
        try:
            for panel_index,path in enumerate(args.checkpoint):
                source = load_checkpoint(path)
                count = min(args.actors,source.config.population)
                events = [(a,p) for a in range(count) for p in range(5)]
                variants = [0]+batches
                panel = dict(checkpoint=str(Path(path).resolve()),start_cycle=source.cycle,
                    population=source.config.population,goods=source.config.goods,
                    friends=source.config.acquaintances,active_friends=source.config.active_acquaintances,
                    effective_config=asdict(source.config),trials=[],timings={},status='running')
                report['panels'].append(panel)
                assert source.config.active_acquaintances == source.config.acquaintances
                oracle = None
                if not args.cycles:
                    oracle = clone(source,reset=True)
                    native.run_basket_agent_events(oracle,events,score_lookahead=1,
                        target_cache=True,score_precision=32,packed_scores=True)
                for batch in variants:
                    owner = make(source,batch)
                    owner.run_actor_events(events[:5])
                    cp = release(owner)
                    del owner
                    gc.collect()
                    cp.get_default_memory_pool().free_all_blocks()
                for repeat in range(args.repeats):
                    order = variants if repeat%2 == 0 else list(reversed(variants))
                    for batch in order:
                        owner = make(source,batch)
                        owner.stream.synchronize()
                        imported = memory(cp)
                        variant = (f'{args.reuse_mode}_reuse_graph{batch}' if batch else f'graph{batches[0]}') if args.score_reuse else (
                            f'graph{batch}' if batch else 'normal')
                        if args.exact_budget:
                            variant = f'exact_budget_graph{batch}' if batch else f'graph{batches[0]}'
                        if args.breadth_table:
                            variant = f'breadth_table_graph{batch}' if batch else f'graph{batches[0]}'
                        if args.observation_mode:
                            variant = f'observation_{args.observation_mode}_graph{batch}' if batch else f'graph{batches[0]}'
                            if args.observation_mode=='fused' and not batch:
                                variant=f'combined_graph{batches[0]}'
                        if args.common_update_gate:
                            variant=f'common_gate_graph{batch}' if batch else f'combined_graph{batches[0]}'
                        if args.accepted_commit:
                            variant=f'accepted_commit_graph{batch}' if batch else f'combined_graph{batches[0]}'
                        if args.live_bounds:
                            variant=f'live_bounds_graph{batch}' if batch else f'combined_graph{batches[0]}'
                        if args.frontier_certificate:
                            variant=f'frontier_certificate_graph{batch}' if batch else f'combined_graph{batches[0]}'
                        if args.empty_consumption:
                            variant=f'empty_consumption_{args.consumption_guard}_graph{batch}' if batch else f'combined_graph{batches[0]}'
                            if batch and args.consumption_scope=='rows-and-offers':variant=f'screened_consumption_graph{batch}'
                        if args.observation_delta:
                            variant=f'observation_delta_graph{batch}' if batch else f'combined_graph{batches[0]}'
                        if args.single_cta:
                            variant=f'single_cta{args.single_cta_threads}_graph{batch}' if batch else f'combined_graph{batches[0]}'
                        if args.warp_team:
                            variant=f'warp_team{args.warp_team_blocks}x{args.warp_team_threads}_graph{batch}' if batch else f'combined_graph{batches[0]}'
                        if args.need_positivity:
                            variant=f'need_positivity_{args.need_positivity_mode}_graph{batch}' if batch else f'combined_graph{batches[0]}'
                            if batch and args.need_positivity_cache_observations:
                                variant=f'need_positivity_{args.need_positivity_mode}_cached_graph{batch}'
                            if batch and args.need_positivity_parallel_selected:
                                variant+='-parallel-selected'
                        if args.positive_proof:
                            variant=f'positive_proof_graph{batch}' if batch else f'proof_control_{args.positive_proof_control}_graph{batches[0]}'
                        trial = dict(repeat=repeat,batch=batch,variant=variant,
                            samples=[],imported_memory=imported,session_sha256=owner.session.source_hash)
                        if args.cycles:
                            oracle = clone(source)
                        for i in range(args.cycles or 1):
                            start = time.perf_counter()
                            snapshot = owner.step() if args.cycles else owner.run_actor_events(events)
                            if args.checkpoint_dir and i+1 == args.cycles:
                                save_checkpoint(owner.export_engine(),args.checkpoint_dir/f'panel{panel_index}_gpu_{batch}_{repeat}',compressed=False)
                            owner.stream.synchronize()
                            elapsed = time.perf_counter()-start
                            rust_seconds = None
                            if args.cycles:
                                start = time.perf_counter()
                                expected_snapshot = oracle.step()
                                assert oracle._native_basket_execution['selected'] == 'optimized'
                                if args.checkpoint_dir and i+1 == args.cycles:
                                    save_checkpoint(oracle,args.checkpoint_dir/f'panel{panel_index}_rust_{batch}_{repeat}',compressed=False)
                                rust_seconds = time.perf_counter()-start
                                assert snapshot == expected_snapshot
                            actual = owner.export_engine()
                            compare(actual,oracle)
                            sample = dict(cycle=actual.cycle,seconds=elapsed,rust_seconds=rust_seconds,
                                proposed=actual._proposed_trade_count,accepted=actual._accepted_trade_count,
                                exact_all_arrays_counters_scalars_history_snapshot=True,
                                checkpoint_included=bool(args.checkpoint_dir and i+1 == args.cycles))
                            trial['samples'].append(sample)
                            print(json.dumps(dict(panel=panel_index,repeat=repeat,variant=trial['variant'],**sample)),flush=True)
                            del actual
                        trial.update(stats=dict(owner.stats),completed_memory=memory(cp))
                        trial['session_kernel_attributes']=owner.session.kernel.attributes
                        if batch or paired:
                            trial.update(device_kernel_hashes=owner._actor_graph.source_hashes,
                                driver_version=owner._actor_graph.api.version,
                                cooperative_grid_limit=owner._actor_graph.occupancy_limit)
                        if hasattr(owner,'experimental_session_sha256'):
                            trial['experimental_session_sha256'] = owner.experimental_session_sha256
                        if args.score_reuse and batch:
                            with owner.stream:
                                trial['score_counts_first_rescored_reused'] = cp.asnumpy(
                                    owner._actor_graph.score_counts).tolist()
                        panel['trials'].append(trial)
                        panel['timings'].setdefault(trial['variant'],[]).extend(s['seconds'] for s in trial['samples'])
                        panel['medians'] = {v:statistics.median(t) for v,t in panel['timings'].items()}
                        save()
                        cp = release(owner)
                        del owner
                        if args.cycles:
                            del oracle
                        gc.collect()
                        cp.get_default_memory_pool().free_all_blocks()
                panel['status'] = 'complete'
                save()
            report['status'] = 'complete'
        except BaseException as error:
            report.update(status='failed',failure=repr(error))
            save()
            raise
    save()


if __name__ == '__main__':
    main()
