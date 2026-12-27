"""Observational critical-path timers in an isolated search-kernel variant."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from emergent_money.agent_wave_probe import COUNTERS, _worker_setup, compare_states, native_binary_path
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from emergent_money.basket_gpu_observation_sum_probe import (observation_sum_source,
    ObservationSumBasketPopulation,SkipConsumptionObservationPopulation,
    CombinedObservationSumPopulation)
from emergent_money.basket_gpu_observation_fused_probe import (fused_observation_source,
    FusedObservationBasketPopulation)
from emergent_money.basket_gpu_session import specialize_session_source
from emergent_money.basket_gpu_probe_scratch import bind_trace_tail
from emergent_money.basket_gpu_transaction_profile import (TRANSACTION_TIMES,TRANSACTION_COUNTS,
    transaction_profile_source,transaction_profile_result)
from emergent_money.basket_gpu_grid_wait_profile import (GRID_WAIT_FIELDS,
    grid_wait_profile_source,grid_wait_profile_result)
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from sweep_basket_gpu_launch import prepared


STAGES = ('initialization', 'row_search_and_grid_wait', 'global_winner',
    'quantity_planning', 'accounting', 'cache_invalidation', 'commit_grid_wait')


def instrument(source, *, observation_mode=None):
    """Keep the normal ABI and store counters after the bounded trace arena."""
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one instrumentation anchor: {old!r}')
        source = source.replace(old, new)

    edit('typedef unsigned long long Key;', '''typedef unsigned long long Key;
__device__ __forceinline__ Key diagnostic_timer() {
    Key value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}''')
    edit('    const int cells=F*G;', '''    Key* profile=(Key*)(trace+(long long)max_attempts*10);
    Key mark=tid==0?diagnostic_timer():0;
    const int cells=F*G;''')
    edit('    for(int iteration=0;iteration<chunk && !control[2];++iteration) {', '''    if(tid==0) {Key now=diagnostic_timer();profile[0]+=now-mark;mark=now;}
    for(int iteration=0;iteration<chunk && !control[2];++iteration) {''')
    edit('        // The winner is the smallest score key,', '''        if(tid==0) {Key now=diagnostic_timer();profile[1]+=now-mark;mark=now;}
        // The winner is the smallest score key,''')
    observation_condition=('if(deal!=2 && !observation_valid[need])'
        if observation_mode in ('skip-consumption','combined','fused') else 'if(!observation_valid[need])')
    anchor='            '+observation_condition+' {'
    edit(anchor, '            Key row_mark=threadIdx.x==0?diagnostic_timer():0;\n'+anchor)
    edit('            __shared__ double max_need;', '''            if(threadIdx.x==0) {
                Key now=diagnostic_timer();profile[8+blockIdx.x*4]+=now-row_mark;row_mark=now;
            }
            __shared__ double max_need;''')
    edit('            Key chosen=INVALID_KEY;\n            if(max_need>0. && !sorted)', '''            if(threadIdx.x==0) {
                Key now=diagnostic_timer();profile[9+blockIdx.x*4]+=now-row_mark;row_mark=now;
            }
            Key chosen=INVALID_KEY;
            if(max_need>0. && !sorted)''')
    edit('                dirty[need]=0;\n            }\n            __syncthreads();', '''                dirty[need]=0;
                Key now=diagnostic_timer();profile[10+blockIdx.x*4]+=now-row_mark;
                ++profile[11+blockIdx.x*4];
            }
            __syncthreads();''')
    edit('            commit.active=0;', '''            Key now=diagnostic_timer();profile[2]+=now-mark;mark=now;
            commit.active=0;''')
    edit('        if(blockIdx.x==0) {\n            __syncthreads();', '''        if(tid==0) {Key now=diagnostic_timer();profile[3]+=now-mark;mark=now;}
        if(blockIdx.x==0) {
            __syncthreads();''')
    edit('                invalidate_after_trade(s,commit,deal,pairwise,raw_keys,forbidden,dirty,', '''                if(threadIdx.x==0) {Key now=diagnostic_timer();profile[4]+=now-mark;mark=now;}
                invalidate_after_trade(s,commit,deal,pairwise,raw_keys,forbidden,dirty,''')
    edit('                    own,supply,accept,frontiers,best,deps);', '''                    own,supply,accept,frontiers,best,deps);
                if(threadIdx.x==0) {Key now=diagnostic_timer();profile[5]+=now-mark;mark=now;}''')
    if 'refresh_common_pairs(' in source:
        call = ('                update_common_pairs(own,accept,common,G,F,commit.need,commit.offer);'
            if 'update_common_pairs(' in source else '                refresh_common_pairs(own,accept,common,G,cells);')
        edit(call, call+'''
                if(threadIdx.x==0) {
                    Key now=diagnostic_timer();profile[8+gridDim.x*4]+=now-mark;mark=now;
                }''')
    edit('        session_barrier(grid);\n    }\n}', '''        session_barrier(grid);
        if(tid==0) {Key now=diagnostic_timer();profile[6]+=now-mark;mark=now;++profile[7];}
    }
}''')
    return source


def install(owner, *, observation_mode=None, transaction_detail=False, grid_wait_detail=False):
    if transaction_detail and grid_wait_detail:
        raise ValueError('Profile detail candidates independently, not stacked')
    path = Path(__file__).resolve().parents[1] / 'src/emergent_money/backend/basket_session_kernel.cu'
    source = path.read_text(encoding='utf-8')
    if observation_mode=='fused':
        source = fused_observation_source(source)
    elif observation_mode:
        source = observation_sum_source(source,observation_mode)
    source = instrument(source,observation_mode=observation_mode)
    if transaction_detail:
        source=transaction_profile_source(source)
    if grid_wait_detail:
        source=grid_wait_profile_source(source)
    source=bind_trace_tail(source,owner.session._attempt_capacity)
    source = specialize_session_source(source, owner.goods, owner.friends)
    owner.session.kernel = owner.cp.RawKernel(source, 'basket_session',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
        enable_cooperative_groups=True)
    # Publishing only reads the normal prefix. The extra row is diagnostic,
    # reused across sessions, and never changes their configured attempt limit.
    counters = 9+4*owner.session.blocks
    if transaction_detail:
        counters+=len(TRANSACTION_TIMES)+len(TRANSACTION_COUNTS)
    if grid_wait_detail:
        counters+=len(GRID_WAIT_FIELDS)*owner.session.blocks
    trace = owner.cp.empty((owner.session._attempt_capacity+(counters+9)//10, 10), owner.cp.float64)
    owner.session.scratch['trace'] = trace
    profile = trace[owner.session._attempt_capacity:].reshape(-1).view(owner.cp.uint64)[:counters]
    profile.fill(0)
    return profile, hashlib.sha256(source.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--actors', type=int, default=512)
    parser.add_argument('--actor-graph-batch',type=int,choices=range(1,9),
        help='Profile the retained ordered actor graph, rather than normal host stage dispatch')
    parser.add_argument('--observation-mode',choices=['guarded','skip-consumption','combined','fused'],
        help='Profile this isolated observation computation using the same ordered actor graph')
    parser.add_argument('--output', required=True)
    parser.add_argument('--transaction-detail',action='store_true',
        help='Read-only winning-transaction detail clocks/counters; NOT speed evidence')
    parser.add_argument('--grid-wait-detail',action='store_true',
        help='Read-only per-block clocks around existing grid barriers; NOT speed evidence')
    args = parser.parse_args()
    if args.actors <= 0:
        parser.error('actors must be positive')
    if args.observation_mode and not args.actor_graph_batch:
        parser.error('Observation experiment requires an explicit actor graph batch')
    if args.transaction_detail and args.grid_wait_detail:
        parser.error('Profile detail candidates independently, not stacked')
    _worker_setup(8)
    with AwakeGuard():
        source = load_checkpoint(args.checkpoint)
        actors = min(args.actors, source.config.population)
        events = [(a, p) for a in range(actors) for p in range(5)]
        oracle = prepared(source)
        native = _load_native_search_module()
        native.run_basket_agent_events(oracle, events, score_lookahead=1,
            target_cache=True, score_precision=32, packed_scores=True)
        def make():
            cls={'guarded':ObservationSumBasketPopulation,
                 'skip-consumption':SkipConsumptionObservationPopulation,
                 'combined':CombinedObservationSumPopulation,
                 'fused':FusedObservationBasketPopulation}.get(args.observation_mode,ActorGraphBasketPopulation)
            return (cls(prepared(source),actor_batch=args.actor_graph_batch)
                if args.actor_graph_batch else ResidentBasketPopulation(prepared(source)))
        owner = make()
        profile, source_hash = install(owner,observation_mode=args.observation_mode,
            transaction_detail=args.transaction_detail,grid_wait_detail=args.grid_wait_detail)
        owner.run_actor_events(events[:5])
        # Reset economic state and timers after compilation/warmup.
        cp = owner.cp
        owner.stream.synchronize()
        if args.actor_graph_batch:
            owner.close_graphs()
        del owner, profile
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        owner = make()
        profile, source_hash = install(owner,observation_mode=args.observation_mode,
            transaction_detail=args.transaction_detail,grid_wait_detail=args.grid_wait_detail)
        owner.stream.synchronize()
        start = time.perf_counter()
        owner.run_actor_events(events)
        owner.stream.synchronize()
        elapsed = time.perf_counter()-start
        actual = owner.export_engine()
        assert not compare_states(actual, oracle)['mismatches']
        assert all(getattr(actual, k) == getattr(oracle, k) for k in COUNTERS)
        assert actual.cycle == oracle.cycle and actual.history == oracle.history
        for name in ('price_average','total_cost_of_tce_in_time','total_cost_of_spoilage_in_time',
                     'total_stock_previous','losers'):
            assert getattr(actual.state.market,name)==getattr(oracle.state.market,name),name
        with owner.stream:
            values = owner.cp.asnumpy(profile)
        row_end=8+4*owner.session.blocks
        row_values = values[8:row_end].reshape(-1, 4)
        output = dict(checkpoint=str(Path(args.checkpoint).resolve()), cycle=source.cycle,
            population=source.config.population, goods=source.config.goods,
            friends=source.config.acquaintances, actors=actors, seconds=elapsed,
            active_friends=source.config.active_acquaintances,effective_config=asdict(source.config),
            critical_path_seconds={name: int(values[i])/1e9 for i, name in enumerate(STAGES)},
            search_iterations=int(values[7]), accepted=actual._accepted_trade_count,
            overlapping_row_block_totals=dict(
                observations_seconds=int(row_values[:, 0].sum())/1e9,
                target_seconds=int(row_values[:, 1].sum())/1e9,
                candidate_scan_reduce_seconds=int(row_values[:, 2].sum())/1e9,
                dirty_rows=int(row_values[:, 3].sum()),
                scope='sum of overlapping block-leader wall times; not additive with critical path'),
            proposed=actual._proposed_trade_count, exact_all_arrays_counters_metadata=True,
            instrumented_source_sha256=source_hash, normal_source_sha256=owner.session.source_hash,
            scope='ordered normal-reset actor prefix; instrumentation overhead included; '
                'tid0 globaltimer critical path includes waits/preemption, not summed GPU busy time; '
                'no market close/metrics/checkpoints; NVIDIA target-specific diagnostic timer')
        output.update(actor_graph_batch=args.actor_graph_batch,stats=dict(owner.stats),
            observation_mode=args.observation_mode,
            native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
            profiler_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if args.observation_mode:
            output['experimental_session_sha256']=owner.experimental_session_sha256
            module=Path(__file__).resolve().parents[1]/('src/emergent_money/basket_gpu_observation_fused_probe.py'
                if args.observation_mode=='fused' else 'src/emergent_money/basket_gpu_observation_sum_probe.py')
            output['observation_module_sha256']=hashlib.sha256(module.read_bytes()).hexdigest()
        if args.actor_graph_batch:
            output['actor_graph_device_kernel_hashes'] = owner._actor_graph.source_hashes
            owner.close_graphs()
        output['critical_path_seconds']['common_pair_refresh'] = int(values[row_end])/1e9
        output['transaction_detail_enabled']=args.transaction_detail
        output['grid_wait_detail_enabled']=args.grid_wait_detail
        output['instrumented_kernel_attributes']=owner.session.kernel.attributes
        if args.transaction_detail:
            detail=transaction_profile_result(values[row_end+1:])
            assert detail['counts']['trace_events']==actual._proposed_trade_count
            assert detail['counts']['accepted_plans']==actual._accepted_trade_count
            output['transaction_detail']=detail
            module=Path(__file__).resolve().parents[1]/'src/emergent_money/basket_gpu_transaction_profile.py'
            output['transaction_profile_module_sha256']=hashlib.sha256(module.read_bytes()).hexdigest()
        if args.grid_wait_detail:
            output['grid_wait_detail']=grid_wait_profile_result(values[row_end+1:],
                owner.session.blocks,int(values[7]))
            module=Path(__file__).resolve().parents[1]/'src/emergent_money/basket_gpu_grid_wait_profile.py'
            output['grid_wait_profile_module_sha256']=hashlib.sha256(module.read_bytes()).hexdigest()
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(output, indent=2), encoding='utf-8')
        print(json.dumps(output), flush=True)


if __name__ == '__main__':
    main()
