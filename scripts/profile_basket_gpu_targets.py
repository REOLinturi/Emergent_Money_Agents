"""Read-only target/cache call counts in an isolated CUDA compilation."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from emergent_money.agent_wave_probe import COUNTERS, _worker_setup, compare_states
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_session import specialize_session_source
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from sweep_basket_gpu_launch import prepared


NAMES = ('target_requests', 'target_computations', 'reserve_norm_checks', 'ordered_budget_sums',
    'selected_ratio_requests', 'selected_ratio_reuses')


def instrument(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected one target-count anchor: {old!r}')
        source = source.replace(old, new)

    edit('    int G, F, history;', '    int G, F, history;\n    Key* counts;')
    edit('    __device__ double maximum_need(int good, int deal) const {',
        '    __device__ double maximum_need(int good, int deal) const {\n'
        '        ++counts[6*blockIdx.x];')
    edit('    __device__ double compute_maximum_need(int good, int deal) const {',
        '    __device__ double compute_maximum_need(int good, int deal) const {\n'
        '        ++counts[6*blockIdx.x+1];')
    edit('            double norm=volume/fmax(own*known*(history>1?history:1),EPS);',
        '            ++counts[6*blockIdx.x+2];\n'
        '            double norm=volume/fmax(own*known*(history>1?history:1),EPS);')
    edit('                double budget=0.;',
        '                ++counts[6*blockIdx.x+3];\n                double budget=0.;')
    edit('    Local s={values,roles,levels,elastic,ids,sold,raw_tce,params,',
        '    Key* counts=(Key*)(trace+(long long)max_attempts*10);\n'
        '    Key* ratio_keys=counts+6*gridDim.x;\n'
        '    Local s={values,roles,levels,elastic,ids,sold,raw_tce,params,')
    edit('        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history};',
        '        targets,target_valid,budget_sensitive,observations,observation_valid,G,F,history,counts};')
    edit('            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;',
        '            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;\n'
        '            ratio_keys[g]=INVALID_KEY;')
    edit('                    double incoming=quotes[peer+3*G+need], outgoing=quotes[peer+4*G+offer];',
        '                    ++counts[6*blockIdx.x+4];\n'
        '                    if(ratio_keys[need]==key) ++counts[6*blockIdx.x+5];\n'
        '                    ratio_keys[need]=key;\n'
        '                    double incoming=quotes[peer+3*G+need], outgoing=quotes[peer+4*G+offer];')
    return source


def install(owner):
    if owner.session.warp_rows:
        raise ValueError('Non-atomic diagnostic counts require one target lane per block')
    path = Path(__file__).resolve().parents[1] / 'src/emergent_money/backend/basket_session_kernel.cu'
    source = specialize_session_source(instrument(path.read_text(encoding='utf-8')),
        owner.goods, owner.friends)
    owner.session.kernel = owner.cp.RawKernel(source, 'basket_session',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
        enable_cooperative_groups=True)
    count = owner.session.blocks * len(NAMES)
    trace = owner.cp.empty((owner.max_attempts+(count+owner.goods+9)//10, 10), owner.cp.float64)
    owner.session.scratch['trace'] = trace
    counts = trace[owner.max_attempts:].reshape(-1).view(owner.cp.uint64)[:count]
    counts.fill(0)
    return counts, hashlib.sha256(source.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--actors', type=int, default=512)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.actors <= 0:
        parser.error('actors must be positive')
    _worker_setup(8)
    panels = []
    with AwakeGuard():
        for checkpoint in args.checkpoint:
            source = load_checkpoint(checkpoint)
            actors = min(args.actors, source.config.population)
            events = [(a, p) for a in range(actors) for p in range(5)]
            oracle = prepared(source)
            native = _load_native_search_module()
            native.run_basket_agent_events(oracle, events, score_lookahead=1,
                target_cache=True, score_precision=32, packed_scores=True)
            warm = ResidentBasketPopulation(prepared(source))
            install(warm)
            warm.run_actor_events(events[:5])
            cp = warm.cp
            warm.stream.synchronize()
            del warm
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
            owner = ResidentBasketPopulation(prepared(source))
            counts, source_hash = install(owner)
            owner.stream.synchronize()
            started = time.perf_counter()
            owner.run_actor_events(events)
            owner.stream.synchronize()
            seconds = time.perf_counter()-started
            actual = owner.export_engine()
            assert not compare_states(actual, oracle)['mismatches']
            assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
            assert actual.cycle == oracle.cycle and actual.history == oracle.history
            totals = cp.asnumpy(counts).reshape(-1, len(NAMES)).sum(axis=0)
            panel = dict(checkpoint=str(Path(checkpoint).resolve()), cycle=source.cycle,
                population=source.config.population, goods=source.config.goods,
                friends=source.config.acquaintances, actors=actors, seconds=seconds,
                counts=dict(zip(NAMES, (int(v) for v in totals))),
                reserve_bias=source.config.experimental_exchange_media_reserve_bias,
                reserve_min_acceptance=source.config.experimental_exchange_media_reserve_min_acceptance,
                proposed=actual._proposed_trade_count, accepted=actual._accepted_trade_count,
                exact_all_arrays_counters_metadata=True,
                instrumented_source_sha256=source_hash, normal_source_sha256=owner.session.source_hash)
            panels.append(panel)
            print(json.dumps(panel), flush=True)
            del owner, actual, oracle, counts, source
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(dict(panels=panels,
        scope='instrumented ordered normal-reset actor prefix only; per-block counts use '
            'the existing single target lane, no economic input or parallel f64 sum; '
            'instrumentation overhead included, no cycle/metrics/checkpoint speed claim'), indent=2),
        encoding='utf-8')


if __name__ == '__main__':
    main()
