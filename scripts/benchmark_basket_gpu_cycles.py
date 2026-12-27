"""Complete warmed GPU/Rust cycles; normal metrics, optional checkpoint I/O."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from dataclasses import asdict, replace

import numpy as np

from emergent_money.agent_wave_probe import COUNTERS, compare_states, native_binary_path, _worker_setup
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_actor_driver import DeviceActorBasketPopulation
from emergent_money.basket_gpu_lazy_scores import LazyBasketPopulation
from emergent_money.basket_gpu_quantity_probe import QuantityBasketPopulation
from emergent_money.basket_gpu_control_probe import PinnedControlBasketPopulation
from emergent_money.basket_gpu_row_plan_probe import RowPlanBasketPopulation
from emergent_money.basket_gpu_quote_cache_probe import FrozenQuoteBasketPopulation
from emergent_money.basket_gpu_occupancy_probe import OccupancyGridBasketPopulation
from emergent_money.basket_gpu_positive_common_probe import PositiveCommonBasketPopulation
from emergent_money.basket_gpu_predicate_bitset_probe import PredicateBitsetBasketPopulation
from emergent_money.basket_gpu_observation_prefix_probe import ObservationPrefixBasketPopulation
from emergent_money.basket_gpu_row_publish_probe import RowPublishBasketPopulation
from emergent_money.basket_gpu_effective_cache_probe import EffectiveCacheBasketPopulation
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from basket_gpu_probe_owner import load_probe_owner


def clone(source):
    engine = SimulationEngine(source.config, source.backend, copy.deepcopy(source.state))
    engine.cycle, engine.history = source.cycle, copy.deepcopy(source.history)
    for name in COUNTERS:
        setattr(engine, name, getattr(source, name))
    return engine


def device_memory(cp):
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    return dict(runtime_free=free, runtime_total=total,
        pool_used=pool.used_bytes(), pool_cached=pool.free_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--fresh-population', type=int)
    parser.add_argument('--fresh-goods', type=int)
    parser.add_argument('--fresh-friends', type=int)
    parser.add_argument('--host-score-validation', action='store_true')
    parser.add_argument('--graph-prolog', action='store_true',
        help='Replay unchanged gathering/scoring; record cold graph preparation separately')
    parser.add_argument('--compare-direct', action='store_true',
        help='Alternate matched direct/trial complete cycles (requires a trial option)')
    parser.add_argument('--device-actor-batch', type=int, choices=range(1, 9),
        help='Explicit bounded device-driver trial; all actors still execute serially')
    parser.add_argument('--lazy-scores', action='store_true',
        help='Exact frozen keys materialized on eligibility/dependency use; explicit trial only')
    parser.add_argument('--initial-eligible-scores',action='store_true',
        help='With --lazy-scores, compute initially eligible keys in parallel first')
    parser.add_argument('--quantity-gain-sqrt',action='store_true',
        help='Exact f32 final price-root cast; preserves unrounded >1 gain predicate')
    parser.add_argument('--quantity-cap-shortcut',action='store_true',
        help='Skip only rigorously nonbinding peer-capacity division')
    parser.add_argument('--pinned-control',action='store_true',
        help='Reuse an owned 20-byte pinned transfer buffer; unchanged blocking flags/kernels')
    parser.add_argument('--row-plan',action='store_true',
        help='Speculative row-local quantities; unchanged canonical binding winner')
    parser.add_argument('--row-plan-full-trade',action='store_true',
        help='With --row-plan, include speculative original price/commit arithmetic')
    parser.add_argument('--frozen-quote-cache',action='store_true',
        help='Exact last-key memoization of frozen session ratios/final price quotes')
    parser.add_argument('--occupancy-grid',action='store_true',
        help='Cooperative grid limited by actual compiled-kernel occupancy')
    parser.add_argument('--positive-common',action='store_true',
        help='Exact live per-need positive common lists; all exhaustive scores retained')
    parser.add_argument('--predicate-bitsets',action='store_true',
        help='Exact live common/frozen-score bitsets; no choice-set pruning')
    parser.add_argument('--observation-prefixes',action='store_true',
        help='Exact ascending observation-prefix checkpoints; no delta-sum approximation')
    parser.add_argument('--row-publish',action='store_true',
        help='Fold final row minimum into its leader-only publication barrier')
    parser.add_argument('--effective-cache',action='store_true',
        help='Memoize unchanged session effective needs with exact original f32 rounding')
    parser.add_argument('--grid-blocks',type=int,
        help='With --occupancy-grid, explicit row-worker block count; default goods')
    parser.add_argument('--reference-owner', type=Path,
        help='Explicit saved Python control; required for the rejected graph trial')
    parser.add_argument('--cycles', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--checkpoint-dir')
    parser.add_argument('--checkpoint-every', type=int, default=5)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if (args.row_publish or args.effective_cache) and ((args.row_publish and args.effective_cache) or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.pinned_control or args.quantity_gain_sqrt or args.quantity_cap_shortcut or args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Row publication/effective cache require separate controlled trials')
    if args.observation_prefixes and (args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.pinned_control or args.quantity_gain_sqrt or args.quantity_cap_shortcut or args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Observation prefixes exclude other computational trials')
    if args.predicate_bitsets and (args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.pinned_control or args.quantity_gain_sqrt or args.quantity_cap_shortcut or args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Predicate bitsets exclude other computational trials')
    if args.positive_common and (args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.pinned_control or args.quantity_gain_sqrt or args.quantity_cap_shortcut or args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Positive common indices exclude other computational trials')
    if args.grid_blocks is not None and (not args.occupancy_grid or args.grid_blocks<=0):
        parser.error('--grid-blocks requires --occupancy-grid and a positive count')
    if args.row_plan_full_trade and not args.row_plan:
        parser.error('--row-plan-full-trade requires --row-plan')
    if min(args.cycles, args.repeats, args.workers, args.checkpoint_every) <= 0:
        parser.error('cycle/repeat/worker/checkpoint counts must be positive')
    if args.graph_prolog and args.host_score_validation:
        parser.error('Graph prolog requires device score validation')
    if args.device_actor_batch and (args.graph_prolog or args.reference_owner or args.host_score_validation):
        parser.error('Device driver requires current sources/device validation and excludes graph replay')
    if args.lazy_scores and (args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Lazy scores trial excludes graph replay, reference owner and device driver')
    if args.initial_eligible_scores and not args.lazy_scores:
        parser.error('--initial-eligible-scores requires --lazy-scores')
    quantity_trial=args.quantity_gain_sqrt or args.quantity_cap_shortcut
    if args.occupancy_grid and (args.frozen_quote_cache or args.row_plan or args.pinned_control or quantity_trial or args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Occupancy grid excludes other computational trials')
    if args.frozen_quote_cache and (args.row_plan or args.pinned_control or quantity_trial or args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Frozen-quote caching excludes other computational trials')
    if args.row_plan and (args.pinned_control or quantity_trial or args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Row planning excludes other computational trials')
    if args.pinned_control and (quantity_trial or args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Pinned transport trial excludes other computational trials')
    if quantity_trial and (args.lazy_scores or args.device_actor_batch or args.graph_prolog or args.reference_owner):
        parser.error('Quantity arithmetic trial excludes other computational trials')
    if args.compare_direct and not (args.row_publish or args.effective_cache or args.graph_prolog or args.device_actor_batch or args.lazy_scores or quantity_trial or args.pinned_control or args.row_plan or args.frozen_quote_cache or args.occupancy_grid or args.positive_common or args.predicate_bitsets or args.observation_prefixes):
        parser.error('--compare-direct requires a trial option')
    if args.graph_prolog and args.reference_owner is None:
        parser.error('Rejected graph prolog requires an explicit --reference-owner backup')
    dimensions = (args.fresh_population, args.fresh_goods, args.fresh_friends)
    if any(v is not None for v in dimensions) and (
            any(v is None or v <= 0 for v in dimensions) or args.fresh_friends >= args.fresh_population):
        parser.error('fresh mode requires explicit positive population/goods/friends; friends < population')
    _worker_setup(args.workers)
    os.environ['EM_NATIVE_BASKET_SEARCH'] = 'optimized'
    native = _load_native_search_module()
    trials = []
    probe_owner = load_probe_owner(args.reference_owner)
    trial_variant = ('row_publish' if args.row_publish else 'effective_cache' if args.effective_cache else 'observation_prefixes' if args.observation_prefixes else 'predicate_bitsets' if args.predicate_bitsets else 'positive_common' if args.positive_common else 'occupancy_grid' if args.occupancy_grid else 'frozen_quotes' if args.frozen_quote_cache else 'row_plan_full' if args.row_plan_full_trade else 'row_plan' if args.row_plan else 'pinned_control' if args.pinned_control else
        'quantity_sqrt_cap' if args.quantity_gain_sqrt and args.quantity_cap_shortcut else
        'quantity_sqrt' if args.quantity_gain_sqrt else 'quantity_cap' if args.quantity_cap_shortcut else
        'masked_scores' if args.initial_eligible_scores else 'lazy_scores' if args.lazy_scores else
        f'device_batch{args.device_actor_batch}' if args.device_actor_batch else 'graph')
    def make_owner(engine, trial):
        options = dict(defer_score_validation=not args.host_score_validation)
        if trial and args.row_publish:
            return RowPublishBasketPopulation(engine, **options)
        if trial and args.effective_cache:
            return EffectiveCacheBasketPopulation(engine, **options)
        if trial and args.device_actor_batch:
            return DeviceActorBasketPopulation(engine, batch_actors=args.device_actor_batch, **options)
        if trial and args.lazy_scores:
            return LazyBasketPopulation(engine,precompute_eligible=args.initial_eligible_scores,**options)
        if trial and quantity_trial:
            return QuantityBasketPopulation(engine,gain_sqrt=args.quantity_gain_sqrt,
                cap_shortcut=args.quantity_cap_shortcut,**options)
        if trial and args.pinned_control:
            return PinnedControlBasketPopulation(engine,**options)
        if trial and args.row_plan:
            return RowPlanBasketPopulation(engine,full_trade=args.row_plan_full_trade,**options)
        if trial and args.frozen_quote_cache:
            return FrozenQuoteBasketPopulation(engine,**options)
        if trial and args.occupancy_grid:
            return OccupancyGridBasketPopulation(engine,blocks=args.grid_blocks,**options)
        if trial and args.positive_common:
            return PositiveCommonBasketPopulation(engine,**options)
        if trial and args.predicate_bitsets:
            return PredicateBitsetBasketPopulation(engine,**options)
        if trial and args.observation_prefixes:
            return ObservationPrefixBasketPopulation(engine,**options)
        if trial:
            options['graph_prolog'] = True
        return (probe_owner if trial else ResidentBasketPopulation)(engine, **options)
    with AwakeGuard():
        source = load_checkpoint(args.checkpoint)
        if args.fresh_population is not None:
            source = SimulationEngine.create(replace(source.config, population=args.fresh_population,
                goods=args.fresh_goods, acquaintances=args.fresh_friends,
                active_acquaintances=args.fresh_friends, demand_candidates=args.fresh_goods,
                supply_candidates=args.fresh_goods))
        variants = [False, True] if args.compare_direct else [bool(
            args.row_publish or args.effective_cache or args.graph_prolog or args.device_actor_batch or args.lazy_scores or quantity_trial or args.pinned_control or args.row_plan or args.frozen_quote_cache or args.occupancy_grid or args.positive_common or args.predicate_bitsets or args.observation_prefixes)]
        for trial in variants:
            warm = clone(source)
            owner = make_owner(warm, trial)
            owner.reset_cycle()
            owner.run_actor_events([(0, p) for p in range(5)])
            owner.close_market()
            owner.stream.synchronize()
            native.run_basket_agent_events(warm, [(0, p) for p in range(5)],
                score_lookahead=1, target_cache=True, score_precision=32, packed_scores=True)
            cp = owner.cp
            del owner, warm
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
        trial_plan = [(repeat, graph) for repeat in range(args.repeats)
            for graph in (variants if repeat % 2 == 0 else list(reversed(variants)))]
        for repeat, graph in trial_plan:
            variant = trial_variant if graph else 'direct'
            oracle = clone(source)
            owner = make_owner(clone(source), graph)
            owner.stream.synchronize()
            memory = [dict(stage='imported', **device_memory(cp))]
            started = time.perf_counter()
            if graph and args.graph_prolog:
                owner.prepare_session_graphs(range(source.config.population))
            if graph and args.device_actor_batch:
                owner.driver.compile()
            if graph and quantity_trial:
                owner.session.kernel.compile()
            if graph and args.lazy_scores:
                owner.session.kernel.compile()
                owner.session.safe_kernel.compile()
                owner.session.prepare_kernel.compile()
                if args.initial_eligible_scores:
                    owner.session.mask_kernel.compile()
            owner.stream.synchronize()
            graph_prepare_seconds = time.perf_counter()-started if graph and args.graph_prolog else 0.
            memory.append(dict(stage='prepared', **device_memory(cp)))
            gpu_seconds, cpu_seconds, snapshots = [], [], []
            for i in range(args.cycles):
                save = args.checkpoint_dir and ((i+1) % args.checkpoint_every == 0 or i+1 == args.cycles)
                start = time.perf_counter()
                gpu_snapshot = owner.step()
                if save:
                    save_checkpoint(owner.export_engine(), Path(args.checkpoint_dir)/f'gpu_{variant}_{repeat}', compressed=False)
                owner.stream.synchronize()
                gpu_seconds.append(time.perf_counter()-start)
                memory.append(dict(stage='cycle', cycle=owner.metadata['cycle'], **device_memory(cp)))
                start = time.perf_counter()
                cpu_snapshot = oracle.step()
                assert oracle._native_basket_execution['selected'] == 'optimized'
                if save:
                    save_checkpoint(oracle, Path(args.checkpoint_dir)/f'rust_{variant}_{repeat}', compressed=False)
                cpu_seconds.append(time.perf_counter()-start)
                actual = owner.export_engine()
                mismatches = compare_states(oracle, actual)['mismatches']
                assert not mismatches, mismatches
                for name in owner.market_scalar_names:
                    assert getattr(actual.state.market, name) == getattr(oracle.state.market, name), name
                for name in COUNTERS:
                    assert getattr(actual, name) == getattr(oracle, name), name
                assert gpu_snapshot == cpu_snapshot
                assert actual.cycle == oracle.cycle and actual.history == oracle.history
                snapshots.append(dict(cycle=actual.cycle, variant=variant, repeat=repeat,
                    gpu_seconds=gpu_seconds[-1],
                    rust_seconds=cpu_seconds[-1], proposed=actual._proposed_trade_count,
                    accepted=actual._accepted_trade_count,
                    exact_arrays_counters_scalars_history_snapshot=True))
                print(json.dumps(snapshots[-1]), flush=True)
                if owner.stats.get('device_driver_max_kernel_seconds', 0.) > .25:
                    raise RuntimeError('Observed bounded driver dispatch exceeded .25 s; stop further cycles')
                del actual
            trials.append(dict(repeat=repeat, variant=variant, gpu_cycle_seconds=gpu_seconds,
                rust_cycle_seconds=cpu_seconds, gates=snapshots, stats=owner.stats,
                graph_prepare_seconds=graph_prepare_seconds, device_memory=memory,
                session_sha256=owner.session.source_hash,
                positive_common_bytes=getattr(owner.session,'positive_common_bytes',0),
                candidate_bitset_bytes=getattr(owner.session,'candidate_bitset_bytes',0),
                observation_prefix_bytes=getattr(owner.session,'observation_prefix_bytes',0)))
            hashes = dict(population=owner.kernel_hash, stages=owner.stages_hash,
                period=owner.period_hash, market=owner.market_hash, session=owner.session.source_hash,
                scoring_eligibility=owner.session.search.metadata['kernel_sha256'])
            if graph and args.device_actor_batch:
                hashes.update(device_driver=owner.driver_hash, driver_inputs=owner.driver_source_hashes)
            if graph and args.lazy_scores:
                hashes.update(lazy_scores=owner.session.lazy_score_hash)
            device = owner.cp.cuda.runtime.getDeviceProperties(owner.cp.cuda.runtime.getDevice())['name']
            del owner, oracle
            gc.collect()
            cp.get_default_memory_pool().free_all_blocks()
    report = dict(checkpoint=str(Path(args.checkpoint).resolve()), start_cycle=source.cycle,
        population=source.config.population, goods=source.config.goods, friends=source.config.acquaintances,
        cycles=args.cycles, repeats=args.repeats, rayon_workers=args.workers,
        source_kind='fresh initialization; checkpoint supplies config only' if args.fresh_population else
            'checkpoint restart; maturity established separately',
        effective_config=asdict(source.config), deferred_score_validation=not args.host_score_validation,
        graph_prolog=args.graph_prolog,
        device_actor_batch=args.device_actor_batch,
        lazy_scores=args.lazy_scores,
        initial_eligible_scores=args.initial_eligible_scores,
        quantity_gain_sqrt=args.quantity_gain_sqrt,
        quantity_cap_shortcut=args.quantity_cap_shortcut,
        pinned_control=args.pinned_control,
        row_plan=args.row_plan,
        row_plan_full_trade=args.row_plan_full_trade,
        frozen_quote_cache=args.frozen_quote_cache,
        occupancy_grid=args.occupancy_grid,
        positive_common=args.positive_common,
        predicate_bitsets=args.predicate_bitsets,
        observation_prefixes=args.observation_prefixes,
        row_publish=args.row_publish,
        effective_cache=args.effective_cache,
        row_publish_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
            'src/emergent_money/basket_gpu_row_publish_probe.py').read_bytes()).hexdigest() if args.row_publish else None,
        effective_cache_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
            'src/emergent_money/basket_gpu_effective_cache_probe.py').read_bytes()).hexdigest() if args.effective_cache else None,
        grid_blocks=args.grid_blocks,
        compare_direct=args.compare_direct,
        reference_owner=str(args.reference_owner.resolve()) if args.reference_owner else None,
        reference_owner_sha256=hashlib.sha256(args.reference_owner.read_bytes()).hexdigest()
            if args.reference_owner else None,
        variant_order=[dict(repeat=repeat, variant=trial_variant if graph else 'direct')
            for repeat, graph in trial_plan],
        population_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_population.py').read_bytes()).hexdigest(),
        device_driver_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_actor_driver.py').read_bytes()).hexdigest()
            if args.device_actor_batch else None,
        lazy_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_lazy_scores.py').read_bytes()).hexdigest()
            if args.lazy_scores else None,
        quantity_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_quantity_probe.py').read_bytes()).hexdigest()
            if quantity_trial else None,
        control_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_control_probe.py').read_bytes()).hexdigest()
            if args.pinned_control else None,
        row_plan_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_row_plan_probe.py').read_bytes()).hexdigest()
            if args.row_plan else None,
        quote_cache_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_quote_cache_probe.py').read_bytes()).hexdigest()
            if args.frozen_quote_cache else None,
        occupancy_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_occupancy_probe.py').read_bytes()).hexdigest()
            if args.occupancy_grid else None,
        positive_common_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_positive_common_probe.py').read_bytes()).hexdigest()
            if args.positive_common else None,
        predicate_bitset_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_predicate_bitset_probe.py').read_bytes()).hexdigest()
            if args.predicate_bitsets else None,
        observation_prefix_owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money/basket_gpu_observation_prefix_probe.py').read_bytes()).hexdigest()
            if args.observation_prefixes else None,
        numpy_version=np.__version__, cupy_version=cp.__version__,
        gpu_device=device.decode() if isinstance(device, bytes) else device,
        kernel_hashes=hashes, native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
        reporting_hashes={name: hashlib.sha256((Path(__file__).resolve().parents[1] /
            'src/emergent_money' / name).read_bytes()).hexdigest()
            for name in ('analytics.py', 'engine.py')},
        checkpoints_included=bool(args.checkpoint_dir), checkpoint_every=args.checkpoint_every,
        trials=trials, median_gpu_cycle_seconds=statistics.median(v for t in trials for v in t['gpu_cycle_seconds']),
        median_gpu_cycle_seconds_by_variant={variant: statistics.median(v for t in trials
            if t['variant'] == variant for v in t['gpu_cycle_seconds'])
            for variant in dict.fromkeys(t['variant'] for t in trials)},
        median_rust_cycle_seconds=statistics.median(v for t in trials for v in t['rust_cycle_seconds']),
        scope='complete warmed cycles with normal metrics/history and declared checkpoint I/O; '
              'excludes source load, clone/import, compilation, separately recorded cold graph preparation '
              'and parity-only exports; CUDA driver free memory includes context/graph allocations '
              'outside the CuPy pool and is not an isolated attribution; not a full-run forecast')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
