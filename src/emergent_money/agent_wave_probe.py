"""Isolated CPU scheduling probes; never selected by the production engine.

Process isolation makes the shadow-state semantics auditable on Windows. Its
copy/IPC cost is deliberately included in wall time, not advertised as CUDA
throughput. Native event phases use exactly the existing basket math.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import mmap
import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .backend.numpy_backend import NumPyBackend
from .config import SimulationConfig
from .engine import SimulationEngine
from .legacy_cycle import LegacyCycleRunner
from .legacy_cycle_native import _check_inventory_policy, _load_native_search_module

COUNTERS = (
    '_cycle_need_total', '_proposed_trade_count', '_accepted_trade_count',
    '_accepted_trade_volume', '_production_total', '_surplus_output_total',
    '_stock_consumption_total', '_leisure_extra_need_total', '_inventory_trade_volume',
)
CPU_MODES = ('sequential', 'ordered-shadow', 'staggered', 'staggered-events',
             'ordered-scores', 'staggered-scores')
SEARCH_VARIANTS = {
    'ordered-targets': dict(target_cache=True, score_precision=0),
    'ordered-radix': dict(target_cache=False, score_precision=32),
    'ordered-fast': dict(target_cache=True, score_precision=32),
    'ordered-fine': dict(target_cache=True, score_precision=24),
    'ordered-coarse': dict(target_cache=True, score_precision=16),
    'ordered-lazy': dict(target_cache=True, score_precision=32, rank_block_size=32),
    'ordered-lazy128': dict(target_cache=True, score_precision=32, rank_block_size=128),
    'ordered-packed': dict(target_cache=True, score_precision=32, packed_scores=True),
    'ordered-packed-coarse': dict(target_cache=True, score_precision=16, packed_scores=True),
    'staggered-packed': dict(target_cache=True, score_precision=32, packed_scores=True),
}
MODES = CPU_MODES + ('ordered-gpu', 'staggered-gpu') + tuple(SEARCH_VARIANTS)


@dataclass
class TaskResult:
    events: tuple[tuple[int, int], ...]
    reads: tuple[int, ...]
    versions: np.ndarray
    changes: dict[str, tuple[np.ndarray, np.ndarray]]
    market_deltas: dict[str, np.ndarray]
    counters: dict[str, int | float]
    native_seconds: float
    task_seconds: float
    returned_bytes: int


@dataclass
class SnapshotDescriptor:
    path: str
    template: Any
    layout: dict[str, tuple[int, tuple[int, ...], str]]
    audit: bool = False


class CowSnapshot:
    """A frozen batch input; workers' writes are private copy-on-write pages."""

    def __init__(self, state, directory: Path, *, audit: bool = False):
        directory.mkdir(parents=True, exist_ok=True)
        template = copy.deepcopy(state)
        layout = {}
        offset = 0
        for name, array in array_fields(state):
            offset = (offset + 63) // 64 * 64
            layout[name] = (offset, array.shape, array.dtype.str)
            offset += array.nbytes
            owner, attribute = resolve_field(template, name)
            setattr(owner, attribute, None)
        file = tempfile.NamedTemporaryFile(prefix='agent_wave_', suffix='.bin', dir=directory, delete=False)
        file.truncate(offset)
        file.flush()
        self.mapping = mmap.mmap(file.fileno(), offset, access=mmap.ACCESS_WRITE)
        self.path = Path(file.name)
        file.close()
        self.descriptor = SnapshotDescriptor(str(self.path), template, layout, audit)
        self.arrays = {
            name: np.ndarray(shape, dtype=dtype, buffer=self.mapping, offset=start)
            for name, (start, shape, dtype) in layout.items()
        }
        self.sync(state)

    def sync(self, state, rows=None):
        for name, array in array_fields(state):
            if rows is None or name.startswith('market.'):
                self.arrays[name][...] = array
            elif len(rows):
                self.arrays[name][rows] = array[rows]

    def close(self):
        self.arrays.clear()
        self.mapping.close()
        self.path.unlink(missing_ok=True)


def _open_snapshot(descriptor: SnapshotDescriptor, access):
    with open(descriptor.path, 'r+b') as handle:
        mapping = mmap.mmap(handle.fileno(), 0, access=access)
    state = copy.deepcopy(descriptor.template)
    for name, (offset, shape, dtype) in descriptor.layout.items():
        owner, attribute = resolve_field(state, name)
        setattr(owner, attribute, np.ndarray(shape, dtype=dtype, buffer=mapping, offset=offset))
    return state, mapping


def _new_contact(agent, config, cycle, friends):
    """Same stateless SplitMix64 draw as sample_new_friend_internal."""
    mask = (1 << 64) - 1
    known = set(int(friend) for friend in friends if friend >= 0)
    value = (max(config.seed, 0) + (cycle + 1) * 1_000_003 + agent * 97 + 17) & mask
    for _ in range(max(config.acquaintances * 2, 8)):
        value = (value + 0x9e3779b97f4a7c15) & mask
        mixed = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & mask
        mixed = ((mixed ^ (mixed >> 27)) * 0x94d049bb133111eb) & mask
        candidate = (mixed ^ (mixed >> 31)) % config.population
        if candidate != agent and candidate not in known:
            return candidate
    return next((candidate for candidate in range(config.population)
                 if candidate != agent and candidate not in known), -1)


def array_fields(value, prefix: str = ''):
    for field in fields(value):
        child = getattr(value, field.name)
        name = f'{prefix}.{field.name}' if prefix else field.name
        if isinstance(child, np.ndarray):
            yield name, child
        elif is_dataclass(child):
            yield from array_fields(child, name)


def resolve_field(state, name: str):
    owner = state
    parts = name.split('.')
    for part in parts[:-1]:
        owner = getattr(owner, part)
    return owner, parts[-1]


def native_events(engine, events, *, score_lookahead=0, score_exchange_batches=False,
                  score_provider=None, search_options=None) -> None:
    native = _load_native_search_module()
    if native is None or not hasattr(native, 'run_basket_agent_events'):
        raise RuntimeError('Rebuild the native extension with run_basket_agent_events first')
    if engine.config.experimental_personal_prices:
        _check_inventory_policy(native, engine.config)
    if search_options:
        native.run_basket_agent_events(engine, list(events), score_lookahead,
            score_exchange_batches, score_provider, **search_options)
    elif score_provider is not None:
        native.run_basket_agent_events(engine, list(events), score_lookahead,
                                       score_exchange_batches, score_provider)
    elif score_lookahead:
        native.run_basket_agent_events(engine, list(events), score_lookahead, score_exchange_batches)
    else:
        native.run_basket_agent_events(engine, list(events))


def native_binary_path() -> Path:
    native = _load_native_search_module()
    if native is None or not hasattr(native, 'run_basket_agent_events'):
        raise RuntimeError('Native probe build is unavailable')
    # Maturin's package __file__ is a Python wrapper, not the loaded DLL.
    implementation = importlib.import_module(native.run_basket_agent_events.__module__)
    return Path(implementation.__file__).resolve()


def staggered_events(count: int, width: int):
    """Serial semantic oracle for the same publication order as the B probe."""
    if count < 0 or width <= 0:
        raise ValueError('Invalid event schedule size')
    active: dict[int, int] = {}
    next_agent = 0
    admission_rate = max(1, width // 5)
    while active or next_agent < count:
        admissions = min(admission_rate, width - len(active), count - next_agent)
        for _ in range(admissions):
            active[next_agent] = 0
            next_agent += 1
        yield from ((agent, phase) for agent, phase in active.items() if phase not in (1, 3))
        yield from ((agent, phase) for agent, phase in active.items() if phase in (1, 3))
        active = {agent: phase + 1 for agent, phase in active.items() if phase < 4}


def _worker_setup(threads: int) -> None:
    os.environ['RAYON_NUM_THREADS'] = str(threads)
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.SetPriorityClass.restype = wintypes.BOOL
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x40):
            raise ctypes.WinError(ctypes.get_last_error())


def _task(payload) -> TaskResult:
    config, cycle, before, versions, events = payload
    started = time.perf_counter()
    descriptor = before if isinstance(before, SnapshotDescriptor) else None
    mappings = []
    if descriptor is not None:
        before, original_mapping = _open_snapshot(descriptor, mmap.ACCESS_READ)
        after, private_mapping = _open_snapshot(descriptor, mmap.ACCESS_COPY)
        mappings.extend((original_mapping, private_mapping))
    else:
        after = copy.deepcopy(before)
    engine = SimulationEngine(config, NumPyBackend(), after)
    engine.cycle = cycle
    for name in COUNTERS:
        setattr(engine, name, 0)
    reads: set[int] = {agent for agent, _ in events}
    # Complete native sessions and exchange/end phases read local friends.
    # Include both old and newly introduced contacts before accepting reuse.
    for agent, phase in events:
        if phase in (1, 2, 3, 4):
            reads.update(int(friend) for friend in before.friend_id[agent] if friend >= 0)
        if phase == 2:
            new_friend = _new_contact(agent, config, cycle, before.friend_id[agent])
            if new_friend >= 0:
                reads.add(new_friend)
    native_started = time.perf_counter()
    native_events(engine, events)
    native_seconds = time.perf_counter() - native_started
    for agent, phase in events:
        if phase in (1, 2, 3, 4):
            reads.update(int(friend) for friend in after.friend_id[agent] if friend >= 0)

    changes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    market_deltas: dict[str, np.ndarray] = {}
    before_arrays = dict(array_fields(before))
    returned_bytes = 0
    scope = np.array(sorted(reads), dtype=np.intp)
    for name, array in array_fields(after):
        previous = before_arrays[name]
        if name.startswith('market.'):
            if np.array_equal(previous, array):
                continue
            if name not in ('market.periodic_tce_cost', 'market.periodic_spoilage'):
                raise RuntimeError(f'Unexpected market write in an agent event: {name}')
            delta = array.astype(np.float64) - previous.astype(np.float64)
            market_deltas[name] = delta
            returned_bytes += delta.nbytes
            continue
        if array.ndim == 0 or array.shape[0] != config.population:
            raise RuntimeError(f'Untracked non-agent state array: {name}')
        if descriptor is not None and not descriptor.audit:
            changed = array[scope] != previous[scope]
        else:
            changed = array != previous
        if changed.ndim > 1:
            changed = np.any(changed, axis=tuple(range(1, changed.ndim)))
        rows = np.flatnonzero(changed)
        if descriptor is not None and not descriptor.audit:
            rows = scope[rows]
        elif descriptor is not None and np.any(~np.isin(rows, scope)):
            raise RuntimeError(f'Native write outside declared read/write scope: {name}')
        if rows.size:
            # Writes are dependencies too. This scan audits every agent array,
            # rather than assuming only the selected barter dyad was changed.
            reads.update(int(row) for row in rows)
            values = array[rows].copy()
            changes[name] = (rows, values)
            returned_bytes += rows.nbytes + values.nbytes
    read_ids = tuple(sorted(reads))
    return TaskResult(
        events, read_ids, versions[list(read_ids)].copy(), changes, market_deltas,
        {name: getattr(engine, name) for name in COUNTERS}, native_seconds,
        time.perf_counter() - started, returned_bytes,
    )


def result_is_current(result: TaskResult, versions: np.ndarray) -> bool:
    return np.array_equal(result.versions, versions[list(result.reads)])


def apply_result(engine, result: TaskResult, versions: np.ndarray) -> set[int]:
    if not result_is_current(result, versions):
        raise ValueError('Cannot publish a stale shadow result')
    changed_rows: set[int] = set()
    for name, (rows, values) in result.changes.items():
        owner, attribute = resolve_field(engine.state, name)
        getattr(owner, attribute)[rows] = values
        changed_rows.update(int(row) for row in rows)
    for name, delta in result.market_deltas.items():
        owner, attribute = resolve_field(engine.state, name)
        target = getattr(owner, attribute)
        target[...] = (target.astype(np.float64) + delta).astype(target.dtype)
    for name, value in result.counters.items():
        setattr(engine, name, getattr(engine, name) + value)
    if changed_rows:
        versions[list(changed_rows)] += 1
    return changed_rows


def _live_events(engine, events, versions, changed_out=None) -> float:
    actors = {agent for agent, _ in events}
    affected = set(actors)
    for agent in actors:
        affected.update(int(friend) for friend in engine.state.friend_id[agent] if friend >= 0)
    for agent, phase in events:
        if phase == 2:
            candidate = _new_contact(agent, engine.config, engine.cycle, engine.state.friend_id[agent])
            if candidate >= 0:
                affected.add(candidate)
    started = time.perf_counter()
    native_events(engine, events)
    elapsed = time.perf_counter() - started
    for agent in actors:
        affected.update(int(friend) for friend in engine.state.friend_id[agent] if friend >= 0)
    # Conservative live invalidation avoids an expensive full-state diff. It
    # may reject unchanged readers, but cannot make stale work seem current.
    versions[list(affected)] += 1
    if changed_out is not None:
        changed_out.update(affected)
    return elapsed


def _run_shadow_wave(engine, jobs, versions, executor, stats, arena=None) -> None:
    if arena is None:
        snapshot = copy.deepcopy(engine.state)
    else:
        snapshot = arena.descriptor
    frozen_versions = versions.copy()
    payloads = [(engine.config, engine.cycle, snapshot, frozen_versions, job) for job in jobs]
    if executor is None:
        results = [_task(payload) for payload in payloads]
    else:
        futures = [executor.submit(_task, payload) for payload in payloads]
        # Also on failure, no worker may retain a mapped batch when it is
        # rewritten or closed by the parent.
        wait(futures)
        results = [future.result() for future in futures]
    stats['waves'] += 1
    stats['max_parallel_tasks'] = max(stats['max_parallel_tasks'], len(jobs))
    for result in results:
        stats['shadow_tasks'] += 1
        stats['native_work_seconds'] += result.native_seconds
        stats['task_work_seconds'] += result.task_seconds
        stats['returned_bytes'] += result.returned_bytes
        if result_is_current(result, versions):
            changed = apply_result(engine, result, versions)
            stats['reused_tasks'] += 1
        else:
            stats['recomputed_tasks'] += 1
            changed = set()
            stats['native_work_seconds'] += _live_events(engine, result.events, versions, changed)
        if arena is not None:
            arena.sync(engine.state, sorted(changed))


def run_probe_cycle(engine, mode: str, *, width: int = 4, executor=None, agent_limit=None,
                    shared_snapshot: bool = False, audit_scope: bool = False):
    if mode not in MODES or width <= 0:
        raise ValueError('Invalid probe mode or wave width')
    native = _load_native_search_module()
    if native is None or not hasattr(native, 'run_basket_agent_events'):
        raise RuntimeError('Native event entrypoint is unavailable')
    config = engine.config
    if not config.experimental_agent_basket_planning or not config.experimental_native_stage_math:
        raise ValueError('Probe requires the retained native basket model')
    if config.legacy_extra_demand_round:
        raise ValueError('The event probe does not implement the legacy extra round')
    if config.experimental_hybrid_consumption_stage or config.experimental_hybrid_surplus_stage:
        raise ValueError('Do not combine the probe with retired hybrid paths')
    if config.experimental_parallel_phenomenon_exchange or config.experimental_session_clearing_phenomenon_exchange:
        raise ValueError('Do not combine the probe with retired synchronized paths')
    if (mode.endswith(('-scores', '-gpu')) or mode in SEARCH_VARIANTS) and (
        not config.experimental_session_replan_after_trade
        or config.experimental_session_disable_replan_cache
        or config.experimental_session_candidate_depth != 1
    ):
        raise ValueError('Score-wave probes require enabled depth-1 after-trade replanning/cache')
    count = config.population if agent_limit is None else min(agent_limit, config.population)
    if count <= 0:
        raise ValueError('agent_limit must be positive')
    runner = LegacyCycleRunner(engine)
    stock_before = float(np.sum(engine.state.stock, dtype=np.float64))
    runner._reset_cycle_state()
    versions = np.zeros(config.population, dtype=np.int64)
    stats = dict(waves=0, shadow_tasks=0, reused_tasks=0, recomputed_tasks=0,
                 max_parallel_tasks=0, native_work_seconds=0.0, task_work_seconds=0.0,
                 returned_bytes=0, completed_agents=count, partial_cycle=count != config.population)
    started = time.perf_counter()
    with ExitStack() as cleanup:
        arena = (CowSnapshot(engine.state, Path(__file__).resolve().parents[2] / 'tmp', audit=audit_scope)
                 if shared_snapshot and mode in ('ordered-shadow', 'staggered') else None)
        if arena is not None:
            cleanup.callback(arena.close)
        _probe_agent_loop(engine, mode, width, count, versions, executor, stats, arena)
    stats['agent_loop_seconds'] = time.perf_counter() - started
    runner._finalize_cycle_after_agent_loop()
    engine.cycle += 1
    snapshot = engine.snapshot_metrics()
    engine.state.market.total_stock_previous = snapshot.stock_total
    engine.history.append(snapshot)
    stats['cycle_seconds'] = time.perf_counter() - started
    if count == config.population:
        stock_after = float(np.sum(engine.state.stock, dtype=np.float64))
        losses = float(np.sum(engine.state.market.periodic_tce_cost, dtype=np.float64)
                       + np.sum(engine.state.market.periodic_spoilage, dtype=np.float64))
        residual = stock_after - stock_before - snapshot.production_total + snapshot.fulfilled_need_total + losses
        stats['physical_balance_residual'] = residual
        stats['physical_balance_relative_error'] = residual / max(snapshot.production_total, 1.0)
        stats['physical_balance_caveat'] = 'Fulfilled need includes sub-minimum residual need clipping; not a strict conservation audit.'
    return snapshot, stats


def _probe_agent_loop(engine, mode, width, count, versions, executor, stats, arena):
    if mode in ('ordered-scores', 'staggered-scores', 'ordered-gpu', 'staggered-gpu') or mode in SEARCH_VARIANTS:
        provider, gpu_before = None, None
        if mode.endswith('-gpu'):
            from .agent_wave_gpu import default_scorer
            provider = default_scorer()
            gpu_before = dict(provider.stats)
        events = ([(agent, phase) for agent in range(count) for phase in range(5)]
                  if mode.startswith('ordered-') else list(staggered_events(count, width)))
        started = time.perf_counter()
        native_events(engine, events, score_lookahead=width,
                      score_exchange_batches=mode.startswith('staggered-'), score_provider=provider,
                      search_options=SEARCH_VARIANTS.get(mode))
        stats['native_work_seconds'] = time.perf_counter() - started
        prepared, validated, invalidated = engine._static_score_probe_stats
        stats.update(score_plans_prepared=prepared, score_sessions_validated=validated,
                     score_sessions_invalidated=invalidated)
        cache_peak = getattr(engine, '_static_score_cache_probe_peak', None)
        if cache_peak is not None:
            stats['score_cache_peak_agents'] = cache_peak
        repairs = getattr(engine, '_static_score_repair_probe_stats', None)
        if repairs is not None:
            stats['score_plans_repaired'], stats['score_friend_tiles_repaired'] = repairs
        search_stats = getattr(engine, '_search_optimization_probe_stats', None)
        if search_stats is not None:
            stats['target_cache_hits'], stats['target_cache_misses'] = search_stats
        if mode in SEARCH_VARIANTS:
            stats['search_options'] = SEARCH_VARIANTS[mode]
        if provider is not None:
            stats['gpu'] = {key: value - gpu_before[key] for key, value in provider.stats.items()
                            if key != 'peak_tile_cells'}
            stats['gpu']['peak_tile_cells'] = provider.stats['peak_tile_cells']
            stats['gpu_configuration'] = dict(provider.metadata)
    elif mode == 'sequential':
        events = [(agent, phase) for agent in range(count) for phase in range(5)]
        stats['native_work_seconds'] = _live_events(engine, events, versions)
    elif mode == 'staggered-events':
        # This removes IPC, not economic dependency validation. Execution is
        # serial; use it for B's semantics, never as evidence of parallel speed.
        events = list(staggered_events(count, width))
        stats['native_work_seconds'] = _live_events(engine, events, versions)
    elif mode == 'ordered-shadow':
        for start in range(0, count, width):
            jobs = [tuple((agent, phase) for phase in range(5))
                    for agent in range(start, min(start + width, count))]
            _run_shadow_wave(engine, jobs, versions, executor, stats, arena)
    else:
        # Admit a small cohort each tick, not the entire society. Agent-local
        # phase progression is never gated on everyone finishing consumption.
        active: dict[int, int] = {}
        next_agent = 0
        admission_rate = max(1, width // 5)
        while active or next_agent < count:
            admissions = min(admission_rate, width - len(active), count - next_agent)
            for _ in range(admissions):
                active[next_agent] = 0
                next_agent += 1
            jobs = []
            for agent, phase in active.items():
                if phase in (1, 3):
                    jobs.append(((agent, phase),))
                else:
                    changed = set()
                    stats['native_work_seconds'] += _live_events(engine, ((agent, phase),), versions, changed)
                    if arena is not None:
                        arena.sync(engine.state, sorted(changed))
            if jobs:
                _run_shadow_wave(engine, jobs, versions, executor, stats, arena)
            active = {agent: phase + 1 for agent, phase in active.items() if phase < 4}


def compare_states(reference, candidate) -> dict[str, Any]:
    mismatches = []
    other = dict(array_fields(candidate.state))
    for name, array in array_fields(reference.state):
        if not np.array_equal(array, other[name]):
            delta = np.abs(array.astype(np.float64) - other[name].astype(np.float64))
            mismatches.append(dict(field=name, entries=int(np.count_nonzero(array != other[name])),
                                   max_abs_diff=float(np.max(delta)),
                                   max_relative_diff=float(np.max(delta / np.maximum(np.abs(array), 1e-12)))))
    return {'mismatches': mismatches, 'agent_arrays_exact': not any(
        not row['field'].startswith('market.') for row in mismatches)}


def health_checks(engine) -> dict[str, Any]:
    state = engine.state
    arrays = dict(array_fields(state))
    nonfinite = [name for name, array in arrays.items()
                 if np.issubdtype(array.dtype, np.floating) and not np.all(np.isfinite(array))]
    retailer = state.role == 11
    return dict(nonfinite_fields=nonfinite, minimum_stock=float(np.min(state.stock)),
                minimum_need=float(np.min(state.need)),
                retailer_negative_margin_count=int(np.count_nonzero(
                    retailer & (state.purchase_price > state.sales_price + 1e-6))))


def structural_diagnostics(engine) -> dict[str, float]:
    state = engine.state
    times = state.recent_production.astype(np.float64) / np.maximum(state.efficiency, 1e-6)
    total = np.sum(times, axis=1)
    focus = np.max(times, axis=1) / np.maximum(total, 1e-12)
    # As in the dashboard, recent output/current efficiency is a time-focus
    # approximation, not a separately logged historical time allocation.
    return dict(producer_role_share=float(np.mean(state.role == 12)),
                retailer_role_share=float(np.mean(state.role == 11)),
                production_time_focus_proxy_mean=float(np.mean(focus)),
                production_time_focus_proxy_over_90_share=float(np.mean(focus >= 0.9)))


def _config(args, seed: int) -> SimulationConfig:
    return SimulationConfig(
        population=args.population, goods=args.goods, acquaintances=args.acquaintances,
        active_acquaintances=args.acquaintances, demand_candidates=args.goods,
        supply_candidates=args.goods, seed=seed,
        experimental_native_stage_math=True, experimental_agent_basket_planning=True,
        experimental_session_replan_after_trade=True,
        experimental_local_liquidity_stock_bias=1.0, experimental_aspirational_stock_target=2.0,
        experimental_exchange_media_reserve_bias=0.5,
        experimental_exchange_media_reserve_min_acceptance=2.0,
        experimental_transparency_learning_mode='recent-count',
        experimental_endogenous_standardization_strength=0.5,
        experimental_endogenous_standardization_need_power=0.5,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--population', type=int, default=120)
    parser.add_argument('--goods', type=int, default=30)
    parser.add_argument('--acquaintances', type=int, default=30)
    parser.add_argument('--cycles', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=0)
    parser.add_argument('--seeds', default='2009,2011,2013')
    parser.add_argument('--width', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--worker-threads', type=int, default=1)
    parser.add_argument('--modes', default=','.join(CPU_MODES))
    parser.add_argument('--resume-from')
    parser.add_argument('--agent-limit', type=int)
    parser.add_argument('--shared-snapshot', action='store_true')
    parser.add_argument('--audit-scope', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    modes = args.modes.split(',')
    if args.cycles <= 0 or args.warmup < 0 or args.workers < 0 or args.worker_threads <= 0:
        parser.error('Invalid cycle/worker settings')
    if any(mode not in MODES for mode in modes):
        parser.error('Unknown mode')
    if args.resume_from and len(args.seeds.split(',')) != 1:
        parser.error('A checkpoint must retain its one original seed')
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    progress = destination.with_suffix('.progress.jsonl')
    _worker_setup(int(os.environ.get('RAYON_NUM_THREADS', '8')))
    pool = (ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
            initializer=_worker_setup, initargs=(args.worker_threads,)) if args.workers else None)
    native_path = native_binary_path()
    source_path = Path(__file__).resolve().parents[2] / 'native/legacy_search/src/lib.rs'
    summary = dict(prototype='Isolated shadow/event/score probes; CUDA only in explicit GPU modes',
                   provenance=dict(native_path=str(native_path),
                       native_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
                       rust_source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest()),
                   args=vars(args), runs=[], engine_caveat=(
                       'Market cost accumulation may differ at float32 rounding boundaries. '
                       'Row-level read sets are conservative and specific to the current native core. '
                       'CPU copy/IPC overhead is included; no production path is promoted.'))
    try:
        for seed in map(int, args.seeds.split(',')):
            if args.resume_from:
                from .long_run import load_checkpoint
                initial = load_checkpoint(args.resume_from)
                if initial.config.seed != seed:
                    parser.error('Checkpoint seed mismatch')
            else:
                initial = SimulationEngine.create(_config(args, seed))
            for _ in range(args.warmup):
                initial.step()
            outputs = {}
            for mode in modes:
                engine = SimulationEngine(initial.config, NumPyBackend(), copy.deepcopy(initial.state))
                engine.cycle = initial.cycle
                engine.history = list(initial.history)
                rows, stats_rows = [], []
                for _ in range(args.cycles):
                    snapshot, stats = run_probe_cycle(engine, mode, width=args.width,
                        executor=pool, agent_limit=args.agent_limit,
                        shared_snapshot=args.shared_snapshot, audit_scope=args.audit_scope)
                    from .long_run import _metrics_payload
                    metric_row = _metrics_payload(snapshot, engine)
                    metric_row.update(structural_diagnostics(engine))
                    rows.append(metric_row)
                    stats_rows.append(stats)
                    with progress.open('a', encoding='utf-8') as handle:
                        handle.write(json.dumps(dict(seed=seed, mode=mode, cycle=engine.cycle,
                            living_standard=metric_row['living_standard_mean'], **stats)) + '\n')
                run = dict(seed=seed, mode=mode, config=asdict(engine.config),
                    start_cycle=initial.cycle, metrics=rows, stats=stats_rows,
                    runtime_seconds=sum(row['cycle_seconds'] for row in stats_rows),
                    health=health_checks(engine))
                outputs[mode] = engine
                if 'sequential' in outputs and mode != 'sequential':
                    run['state_comparison'] = compare_states(outputs['sequential'], engine)
                summary['runs'].append(run)
                destination.write_text(json.dumps(summary, indent=2), encoding='utf-8')
                print(json.dumps(dict(seed=seed, mode=mode, runtime=run['runtime_seconds'],
                    health=run['health'], living_standard=rows[-1]['living_standard_mean'],
                    exact_agent_arrays=run.get('state_comparison', {}).get('agent_arrays_exact'))), flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    main()
