"""Controlled computational launch sweep; serial actor order and Rust parity."""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path

from emergent_money.agent_wave_probe import COUNTERS, compare_states, _worker_setup
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_warp_probe import CompactWarpBasketPopulation
from emergent_money.basket_gpu_row_plan_probe import RowPlanBasketPopulation
from emergent_money.basket_gpu_quote_cache_probe import FrozenQuoteBasketPopulation
from emergent_money.basket_gpu_occupancy_probe import OccupancyGridBasketPopulation
from emergent_money.basket_gpu_positive_common_probe import PositiveCommonBasketPopulation
from emergent_money.basket_gpu_predicate_bitset_probe import PredicateBitsetBasketPopulation
from emergent_money.basket_gpu_observation_prefix_probe import ObservationPrefixBasketPopulation
from emergent_money.basket_gpu_rank_bins_probe import RankBinsBasketPopulation
from emergent_money.basket_gpu_wide_warp_probe import WideWarpBasketPopulation
from emergent_money.basket_gpu_trace_probe import ThinTraceBasketPopulation
from emergent_money.basket_gpu_publication_probe import PublicationEpochBasketPopulation
from emergent_money.basket_gpu_readonly_probe import ReadonlyInputBasketPopulation
from emergent_money.basket_gpu_effective_cache_probe import EffectiveCacheBasketPopulation
from emergent_money.basket_gpu_row_publish_probe import RowPublishBasketPopulation
from emergent_money.basket_gpu_row_queue_probe import RowQueueBasketPopulation
from emergent_money.basket_gpu_conditional_probe import ConditionalBasketPopulation, CONTROL_SOURCE
from emergent_money.basket_gpu_session import specialize_session_source
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard
from basket_gpu_probe_owner import load_probe_owner


def prepared(source):
    engine = SimulationEngine(source.config, source.backend, copy.deepcopy(source.state))
    engine.cycle, engine.history = source.cycle, copy.deepcopy(source.history)
    LegacyCycleRunner(engine)._reset_cycle_state()
    return engine


def use_source(owner, source, *, specialize=False, score_source=None):
    if score_source is not None:
        code = score_source.read_text(encoding='utf-8')
        options = ('--fmad=false', '--ftz=false', '--prec-div=true')
        scorer = owner.session.search
        scorer._score = owner.cp.RawKernel(code, 'wave_score_keys', options=options)
        scorer._score_control = owner.cp.RawKernel(code, 'wave_score_control', options=options)
        filters = (Path(__file__).resolve().parents[1] /
            'src/emergent_money/backend/basket_eligible_kernel.cu').read_text(encoding='utf-8')
        scorer.metadata['kernel_sha256'] = hashlib.sha256((code+filters).encode()).hexdigest()
        scorer.metadata['specialized_dimensions'] = None
    if source is None and not specialize:
        return
    if source is None:
        source = Path(__file__).resolve().parents[1] / 'src/emergent_money/backend/basket_session_kernel.cu'
    code = source.read_text(encoding='utf-8')
    if specialize:
        code = specialize_session_source(code, owner.goods, owner.friends)
    owner.session.kernel = owner.cp.RawKernel(code, 'basket_session',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
        enable_cooperative_groups=True)
    owner.session.source_hash = hashlib.sha256(code.encode()).hexdigest()


def release_trial_memory(cp):
    """Do not retain a different stream's allocation cache for every trial."""
    cp.cuda.runtime.deviceSynchronize()
    gc.collect()
    pool = cp.get_default_memory_pool()
    before = dict(used=pool.used_bytes(), cached=pool.free_bytes())
    pool.free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    free, total = cp.cuda.runtime.memGetInfo()
    return dict(before=before, used=pool.used_bytes(), cached=pool.free_bytes(),
        runtime_free=free, runtime_total=total)


def save_progress(destination, panels, *, status, failure=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    temporary.write_text(json.dumps(dict(panels=panels, status=status, failure=failure,
        scope='normal-reset ordered actor prefix only; no metrics/checkpoint I/O; '
              'cold prolog graph preparation excluded and reported separately; '
              'conditional-session graph preparation included and separately recorded; '
              'launch settings are computational variants, not economic scheduling changes'), indent=2),
        encoding='utf-8')
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True)
    parser.add_argument('--blocks', default='76,32,16,8,4')
    parser.add_argument('--actors', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, choices=(64, 128, 256), default=256)
    parser.add_argument('--thread-choices',
        help='Comma-separated 64/128/256 sizes for alternating paired launch trials')
    parser.add_argument('--reference-session', type=Path)
    parser.add_argument('--reference-blocks',type=int)
    parser.add_argument('--compact-warp-rows',action='store_true',
        help='Explicit complete common-pair list with warp-row observation caching')
    parser.add_argument('--row-plan',action='store_true',
        help='Speculative row-local quantities; original canonical winning commit only')
    parser.add_argument('--row-plan-full-trade',action='store_true',
        help='With --row-plan, also speculate original price/commit quantities without publication')
    parser.add_argument('--frozen-quote-cache',action='store_true',
        help='Memoize unchanged ratios/final prices for the last selected key of each need')
    parser.add_argument('--occupancy-grid',action='store_true',
        help='Compiled-kernel cooperative occupancy gate instead of the one-block/SM cap')
    parser.add_argument('--positive-common',action='store_true',
        help='Exact per-need positive-score common indices, updated on actual membership changes')
    parser.add_argument('--predicate-bitsets',action='store_true',
        help='Exact frozen-positive/live-common bit intersections; not candidate truncation')
    parser.add_argument('--observation-prefixes',action='store_true',
        help='Exact checkpointed ascending observation sums; recompute from earliest changed friend')
    parser.add_argument('--rank-bins',action='store_true',
        help='Exact frozen-key coarse rank index; all candidates and live eligibility retained')
    parser.add_argument('--wide-warp-threads',type=int,choices=(512,1024),
        help='Explicit wide cooperative warp-row trial; actual width recorded separately')
    parser.add_argument('--wide-parallel-observations',action='store_true',
        help='With wide warps, widen observations in parallel but sum in original ascending order')
    parser.add_argument('--thin-attempt-trace',action='store_true',
        help='Omit unused maximum/quote diagnostic fields; retain all population replay fields')
    parser.add_argument('--publication-epoch',action='store_true',
        help='Release/acquire commit publication; retain row-completion grid barrier and serial trades')
    parser.add_argument('--readonly-inputs',action='store_true',
        help='Proven frozen-input non-aliasing declarations; unchanged arithmetic/order')
    parser.add_argument('--effective-cache',action='store_true',
        help='Memoize unchanged session base/level/elastic effective needs with exact f32 rounding')
    parser.add_argument('--row-publish',action='store_true',
        help='Fold final row reduction into leader publication; unchanged canonical minimum')
    parser.add_argument('--row-queue',action='store_true',
        help='Balance independent rows of one actor; retain both grid barriers and serial commits')
    parser.add_argument('--conditional-session',action='store_true',
        help='Isolated bounded graph around unchanged session kernels; not a device actor graph')
    parser.add_argument('--reference-score-source', type=Path,
        help='Compile this generic exhaustive scorer only in the reference variant')
    parser.add_argument('--specialize-dimensions', action='store_true',
        help='Compile current kernel with the unchanged goods/friends dimensions as constants')
    parser.add_argument('--reference-specialize-dimensions', action='store_true',
        help='Apply the same actual-dimension compilation to the reference source')
    parser.add_argument('--score-validation', choices=('device', 'host', 'both'), default='device')
    parser.add_argument('--graph-prolog', choices=('direct', 'graph', 'both'), default='direct')
    parser.add_argument('--reference-owner', type=Path,
        help='Explicit saved Python control; required for the rejected graph trial')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.conditional_session and (args.row_queue or args.row_publish or args.effective_cache or args.readonly_inputs or args.publication_epoch or args.thin_attempt_trace or args.wide_warp_threads or args.rank_bins or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Conditional sessions exclude other trials and source replacement')
    if args.row_queue and (args.row_publish or args.effective_cache or args.readonly_inputs or args.publication_epoch or args.thin_attempt_trace or args.wide_warp_threads or args.rank_bins or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Row queue excludes other trials and source replacement')
    if args.row_publish and (args.effective_cache or args.readonly_inputs or args.publication_epoch or args.thin_attempt_trace or args.wide_warp_threads or args.rank_bins or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Row publication excludes other trials and source replacement')
    if args.effective_cache and (args.readonly_inputs or args.publication_epoch or args.thin_attempt_trace or args.wide_warp_threads or args.rank_bins or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Effective cache excludes other trials and source replacement')
    if args.readonly_inputs and (args.publication_epoch or args.thin_attempt_trace or args.wide_warp_threads or args.rank_bins or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Read-only declarations exclude other trials and source replacement')
    if args.publication_epoch and (args.thin_attempt_trace or args.wide_warp_threads or args.rank_bins or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Publication epochs exclude other trials and source replacement')
    if args.wide_parallel_observations and not args.wide_warp_threads:
        parser.error('--wide-parallel-observations requires --wide-warp-threads')
    if args.thin_attempt_trace and (args.wide_warp_threads or args.rank_bins or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Thin trace excludes other trials and source replacement')
    if args.wide_warp_threads and (args.rank_bins or args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions or args.thread_choices or args.threads!=256):
        parser.error('Wide warp launches exclude other trials and require logical 256 controller threads')
    if args.rank_bins and (args.observation_prefixes or args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Rank bins exclude other trials and source replacement')
    if args.observation_prefixes and (args.predicate_bitsets or args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Observation prefixes exclude other trials and source replacement')
    if args.predicate_bitsets and (args.positive_common or args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Predicate bitsets exclude other trials and source replacement')
    if args.positive_common and (args.occupancy_grid or args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Positive common indices exclude other trials and source replacement')
    if args.row_plan_full_trade and not args.row_plan:
        parser.error('--row-plan-full-trade requires --row-plan')
    if args.frozen_quote_cache and (args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Frozen-quote caching excludes other trials and post-construction source replacement')
    if args.occupancy_grid and (args.frozen_quote_cache or args.row_plan or args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Occupancy grid excludes other trials and post-construction source replacement')
    blocks = list(dict.fromkeys(int(v) for v in args.blocks.split(',')))
    thread_choices = (list(dict.fromkeys(int(v) for v in args.thread_choices.split(',')))
        if args.thread_choices else [args.threads])
    if any(v not in (64, 128, 256) for v in thread_choices):
        parser.error('thread choices must be 64, 128 or 256')
    if args.graph_prolog != 'direct' and args.score_validation == 'host':
        parser.error('Graph prolog requires device score validation')
    if args.graph_prolog != 'direct' and args.reference_owner is None:
        parser.error('Rejected graph prolog requires an explicit --reference-owner backup')
    if args.compact_warp_rows and (args.graph_prolog!='direct' or args.reference_owner):
        parser.error('Compact warp trial excludes graph replay and saved Python owners')
    if args.row_plan and (args.compact_warp_rows or args.graph_prolog!='direct' or args.reference_owner or args.specialize_dimensions):
        parser.error('Row planning excludes other trials and post-construction source replacement')
    if args.reference_blocks is not None and args.reference_blocks<=0:
        parser.error('reference-blocks must be positive')
    if min(args.actors, args.repeats, *blocks) <= 0:
        parser.error('actor/repeat/block counts must be positive')
    _worker_setup(8)
    native = _load_native_search_module()
    probe_owner = load_probe_owner(args.reference_owner)
    def make_owner(engine, blocks, deferred, graph, reference=False):
        options = dict(blocks=blocks, defer_score_validation=deferred)
        if args.wide_warp_threads and not reference:
            options['wide_threads']=args.wide_warp_threads
            options['parallel_observations']=args.wide_parallel_observations
        if args.row_plan and not reference:
            options['full_trade']=args.row_plan_full_trade
        if graph:
            options['graph_prolog'] = True
        owner=(ConditionalBasketPopulation if args.conditional_session and not reference else
            RowQueueBasketPopulation if args.row_queue and not reference else
            RowPublishBasketPopulation if args.row_publish and not reference else
            EffectiveCacheBasketPopulation if args.effective_cache and not reference else
            ReadonlyInputBasketPopulation if args.readonly_inputs and not reference else
            PublicationEpochBasketPopulation if args.publication_epoch and not reference else
            ThinTraceBasketPopulation if args.thin_attempt_trace and not reference else
            WideWarpBasketPopulation if args.wide_warp_threads and not reference else
            RankBinsBasketPopulation if args.rank_bins and not reference else
            ObservationPrefixBasketPopulation if args.observation_prefixes and not reference else
            PredicateBitsetBasketPopulation if args.predicate_bitsets and not reference else
            PositiveCommonBasketPopulation if args.positive_common and not reference else
            OccupancyGridBasketPopulation if args.occupancy_grid and not reference else
            FrozenQuoteBasketPopulation if args.frozen_quote_cache and not reference else
            RowPlanBasketPopulation if args.row_plan and not reference else
            probe_owner if graph else CompactWarpBasketPopulation if
            args.compact_warp_rows and not reference else ResidentBasketPopulation)
        return owner(engine, **options)
    panels = []
    destination = Path(args.output)
    save_progress(destination, panels, status='running')
    with AwakeGuard():
        for path in args.checkpoint:
            source = load_checkpoint(path)
            # Ascending prefix preserves the beginning of a normal serial turn.
            events = [(a, p) for a in range(min(args.actors, source.config.population)) for p in range(5)]
            oracle = prepared(source)
            native.run_basket_agent_events(oracle, events, score_lookahead=1,
                target_cache=True, score_precision=32, packed_scores=True)
            modes = (False, True) if args.score_validation == 'both' else (args.score_validation == 'device',)
            graph_modes = (False, True) if args.graph_prolog == 'both' else (args.graph_prolog == 'graph',)
            variants = [(f'current_blocks{b}_{"device" if deferred else "host"}' +
                (f'_threads{threads}' if len(thread_choices) > 1 else '') +
                (f'_{"graph" if graph else "direct"}' if args.graph_prolog != 'direct' else ''),
                b, None, deferred, None, threads, graph)
                for b in blocks for deferred in modes for threads in thread_choices for graph in graph_modes
                if not graph or deferred]
            if args.reference_session or args.reference_score_source:
                ref_blocks=args.reference_blocks or blocks[0]
                variants.insert(0, (f'reference_blocks{ref_blocks}', ref_blocks, args.reference_session,
                    modes[0], args.reference_score_source, args.threads, False))
            timings = {name: [] for name, _, _, _, _, _, _ in variants}
            hashes = {}
            memory = []
            panel = dict(checkpoint=str(Path(path).resolve()), cycle=source.cycle,
                population=source.config.population, goods=source.config.goods, friends=source.config.acquaintances,
                actors=min(args.actors, source.config.population), repeats=args.repeats,
                threads=args.threads,
                thread_choices=thread_choices,
                variant_threads={v[0]: v[5] for v in variants},
                variant_graph_prolog={v[0]: v[6] for v in variants},
                reference_owner=str(args.reference_owner.resolve()) if args.reference_owner else None,
                reference_owner_sha256=hashlib.sha256(args.reference_owner.read_bytes()).hexdigest()
                    if args.reference_owner else None,
                specialized_current_dimensions=True,
                compact_warp_rows=args.compact_warp_rows,
                row_plan=args.row_plan,
                row_plan_full_trade=args.row_plan_full_trade,
                frozen_quote_cache=args.frozen_quote_cache,
                occupancy_grid=args.occupancy_grid,
                positive_common=args.positive_common,
                predicate_bitsets=args.predicate_bitsets,
                observation_prefixes=args.observation_prefixes,
                rank_bins=args.rank_bins,
                wide_warp_threads=args.wide_warp_threads,
                wide_parallel_observations=args.wide_parallel_observations,
                thin_attempt_trace=args.thin_attempt_trace,
                publication_epoch=args.publication_epoch,
                readonly_inputs=args.readonly_inputs,
                effective_cache=args.effective_cache,
                row_publish=args.row_publish,
                row_queue=args.row_queue,
                conditional_session=args.conditional_session,
                conditional_graph_prepare_included=args.conditional_session,
                variant_actual_threads={v[0]:(args.wide_warp_threads if args.wide_warp_threads and v[2] is None else v[5]) for v in variants},
                explicit_specialization_flag=args.specialize_dimensions,
                specialized_reference_dimensions=args.reference_specialize_dimensions,
                timings=timings, session_hashes=hashes, memory=memory, status='running')
            panels.append(panel)
            for name, block_count, reference, deferred, reference_score, threads, graph in variants:
                warm = make_owner(prepared(source), block_count, deferred, graph,reference is not None)
                use_source(warm, reference, specialize=(args.specialize_dimensions if reference is None
                    else args.reference_specialize_dimensions), score_source=reference_score)
                warm.run_actor_events(events[:5], threads=threads)
                hashes[name] = warm.session.source_hash
                if args.conditional_session and reference is None:
                    panel['conditional_session_probe']=dict(
                        session_source_unchanged=True,max_body_launches=4,
                        control_helper_sha256=hashlib.sha256(CONTROL_SOURCE.encode()).hexdigest(),
                        owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
                            'src/emergent_money/basket_gpu_conditional_probe.py').read_bytes()).hexdigest())
                if args.row_queue and reference is None:
                    panel['row_queue_probe']=dict(scratch_bytes=4,allocation_bytes=80,
                        grid_limits=warm.session._occupancy_limits,attributes=warm.session.kernel.attributes,
                        source_sha256=warm.session.source_hash,owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
                            'src/emergent_money/basket_gpu_row_queue_probe.py').read_bytes()).hexdigest())
                if args.row_publish and reference is None:
                    panel['row_publish_probe']=dict(grid_limits=warm.session._occupancy_limits,
                        attributes=warm.session.kernel.attributes,source_sha256=warm.session.source_hash,
                        owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
                            'src/emergent_money/basket_gpu_row_publish_probe.py').read_bytes()).hexdigest())
                if args.effective_cache and reference is None:
                    panel['effective_cache_probe']=dict(scratch_bytes=warm.session.effective_cache_bytes,
                        grid_limits=warm.session._occupancy_limits,attributes=warm.session.kernel.attributes,
                        source_sha256=warm.session.source_hash,owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
                            'src/emergent_money/basket_gpu_effective_cache_probe.py').read_bytes()).hexdigest())
                if args.readonly_inputs and reference is None:
                    panel['readonly_probe']=dict(grid_limits=warm.session._occupancy_limits,
                        attributes=warm.session.kernel.attributes,source_sha256=warm.session.source_hash,
                        owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
                            'src/emergent_money/basket_gpu_readonly_probe.py').read_bytes()).hexdigest())
                if args.publication_epoch and reference is None:
                    panel['publication_epoch_probe']=dict(scratch_bytes=4,allocation_bytes=80,
                        grid_limits=warm.session._occupancy_limits,attributes=warm.session.kernel.attributes,
                        source_sha256=warm.session.source_hash,owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/
                            'src/emergent_money/basket_gpu_publication_probe.py').read_bytes()).hexdigest())
                if args.thin_attempt_trace and reference is None:
                    panel['trace_probe_owner_sha256']=hashlib.sha256((Path(__file__).resolve().parents[1] /
                        'src/emergent_money/basket_gpu_trace_probe.py').read_bytes()).hexdigest()
                if args.wide_warp_threads and reference is None:
                    panel.setdefault('wide_compiled_kernel',{})[name]=dict(
                        threads=warm.session.wide_threads,blocks=warm.session.blocks,
                        parallel_observations=warm.session.parallel_observations,
                        observation_scratch_bytes=warm.session.wide_observation_bytes,
                        grid_limit=warm.session.wide_grid_limit,attributes=warm.session.kernel.attributes,
                        owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
                            'src/emergent_money/basket_gpu_wide_warp_probe.py').read_bytes()).hexdigest())
                if args.rank_bins and reference is None:
                    panel['rank_bin_bytes']=warm.session.rank_bin_bytes
                    panel['rank_bin_owner_sha256']=hashlib.sha256((Path(__file__).resolve().parents[1] /
                        'src/emergent_money/basket_gpu_rank_bins_probe.py').read_bytes()).hexdigest()
                if args.observation_prefixes and reference is None:
                    panel['observation_prefix_bytes']=warm.session.observation_prefix_bytes
                    panel['observation_prefix_owner_sha256']=hashlib.sha256((Path(__file__).resolve().parents[1] /
                        'src/emergent_money/basket_gpu_observation_prefix_probe.py').read_bytes()).hexdigest()
                if args.predicate_bitsets and reference is None:
                    panel['candidate_bitset_bytes']=warm.session.candidate_bitset_bytes
                    panel['predicate_bitset_owner_sha256']=hashlib.sha256((Path(__file__).resolve().parents[1] /
                        'src/emergent_money/basket_gpu_predicate_bitset_probe.py').read_bytes()).hexdigest()
                if args.positive_common and reference is None:
                    panel['positive_common_bytes']=warm.session.positive_common_bytes
                    panel['positive_common_owner_sha256']=hashlib.sha256((Path(__file__).resolve().parents[1] /
                        'src/emergent_money/basket_gpu_positive_common_probe.py').read_bytes()).hexdigest()
                if args.occupancy_grid and reference is None:
                    panel.setdefault('compiled_kernel_occupancy',{})[name]=dict(
                        blocks=warm.session.blocks,limits=warm.session._occupancy_limits,
                        attributes=warm.session.kernel.attributes,
                        owner_sha256=hashlib.sha256((Path(__file__).resolve().parents[1] /
                            'src/emergent_money/basket_gpu_occupancy_probe.py').read_bytes()).hexdigest())
                panel['scoring_eligibility_hash'] = warm.session.search.metadata['kernel_sha256']
                panel.setdefault('scoring_eligibility_hashes', {})[name] = warm.session.search.metadata['kernel_sha256']
                cp = warm.cp
                warm.stream.synchronize()
                del warm
                memory.append(dict(stage='warmup', variant=name, **release_trial_memory(cp)))
                save_progress(destination, panels, status='running')
            # Reverse the order on alternate repeats to limit clock/load bias.
            for repeat in range(args.repeats):
                trial_variants = variants if repeat % 2 == 0 else list(reversed(variants))
                panel.setdefault('variant_order', []).append([v[0] for v in trial_variants])
                for name, block_count, reference, deferred, reference_score, threads, graph in trial_variants:
                    try:
                        owner = make_owner(prepared(source), block_count, deferred, graph,reference is not None)
                    except Exception as error:
                        save_progress(destination, panels, status='failed', failure=dict(
                            variant=name, repeat=repeat, error=repr(error)))
                        raise
                    use_source(owner, reference, specialize=(args.specialize_dimensions if reference is None
                        else args.reference_specialize_dimensions), score_source=reference_score)
                    if graph:
                        owner.prepare_session_graphs(a for a, phase in events if phase in (1, 3))
                    owner.stream.synchronize()
                    start = time.perf_counter()
                    owner.run_actor_events(events, threads=threads)
                    owner.stream.synchronize()
                    elapsed = time.perf_counter()-start
                    actual = owner.export_engine()
                    assert not compare_states(actual, oracle)['mismatches']
                    assert all(getattr(actual, k) == getattr(oracle, k) for k in COUNTERS)
                    assert actual.cycle == oracle.cycle and actual.history == oracle.history
                    timings[name].append(elapsed)
                    panel.setdefault('control_download_bytes', {})[name] = owner.stats['control_download_bytes']
                    if args.conditional_session and reference is None:
                        panel.setdefault('conditional_graph_preparations', []).append(dict(
                            repeat=repeat,variant=name,included_seconds=owner.session.graph_prepare_seconds,
                            count=len(owner.session._graphs),host_graph_launches=owner.session.stats['host_launches']))
                    if graph:
                        panel.setdefault('graph_preparations', []).append(dict(repeat=repeat,
                            variant=name, seconds=owner.stats['graph_build_seconds'],
                            count=owner.stats['prolog_graph_count'], launches=owner.stats['prolog_graph_launches']))
                    print(json.dumps(dict(checkpoint=path, variant=name, repeat=repeat,
                        seconds=elapsed, proposed=actual._proposed_trade_count,
                        accepted=actual._accepted_trade_count, exact_all_arrays_counters_metadata=True)), flush=True)
                    del owner, actual
                    memory.append(dict(stage='trial', variant=name, repeat=repeat, **release_trial_memory(cp)))
                    panel['medians'] = {k: statistics.median(v) for k, v in timings.items() if v}
                    save_progress(destination, panels, status='running')
            panel.update(status='complete', exact_all_arrays_counters_metadata=True)
            save_progress(destination, panels, status='running')
    save_progress(destination, panels, status='complete')


if __name__ == '__main__':
    main()
