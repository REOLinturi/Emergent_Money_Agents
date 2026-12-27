"""Authoritative CUDA population storage and ordered basket exchange sessions.

Experimental resident owner, not selected by production CLI dispatch.
Complete cycles report through an explicit CPU snapshot boundary.
CPU state is read only on import and returned only by an explicit export.
"""
from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np

from .basket_gpu_session import FIELDS, ResidentBasketSession


def _map_state(value, array_mapper, prefix=''):
    values = {}
    for field in fields(value):
        child = getattr(value, field.name)
        name = f'{prefix}.{field.name}' if prefix else field.name
        if hasattr(child, 'dtype') and hasattr(child, 'shape'):
            values[field.name] = array_mapper(name, child)
        elif is_dataclass(child):
            values[field.name] = _map_state(child, array_mapper, name)
        else:
            values[field.name] = copy.deepcopy(child)
    return type(value)(**values)


def _empty_capture(config, max_attempts):
    """Allocate the local session workspace once, without an oracle/CPU capture."""
    g, f = config.goods, config.acquaintances
    arrays = dict(local=np.zeros((len(FIELDS), f+1, g), np.float32),
        roles=np.zeros((f+1, g), np.int32), levels=np.zeros(f+1, np.float32),
        ids=np.full(f, -1, np.int32), elastic=np.zeros(g, np.float32),
        sold=np.zeros((f, g), np.float32), purchased=np.zeros((f, g), np.float32),
        activity=np.zeros(f, np.float32), transparency=np.zeros((f, g), np.float32),
        times=np.zeros((2, f+1, g), np.int32), tce=np.zeros(g, np.float32),
        params=np.array([config.experimental_local_liquidity_stock_bias,
            config.experimental_local_liquidity_min_sales, config.experimental_aspirational_stock_target,
            config.experimental_exchange_media_reserve_bias,
            config.experimental_exchange_media_reserve_min_acceptance,
            config.experimental_exchange_media_reserve_bootstrap_floor,
            config.min_trade_quantity, config.trade_rounding_buffer], np.float64))
    return dict(arrays=arrays, workspace=dict(goods=g, friends=f,
        packed=np.zeros((3+5*f)*g, np.float32)), deal_type=1,
        max_attempts=max_attempts, history=config.history,
        pairwise=bool(config.experimental_session_pairwise_offer_exhaustion))


class ResidentBasketPopulation:
    """One resident population, one reusable local workspace, serial actors.

    No per-actor state upload/download, global observations or option pruning.
    All population arrays (including untouched market/cycle fields) are owned CUDA
    copies. The original engine is never mutated and must not be treated as a
    live mirror. Only this ordered actor-stage API may advance the device state.
    """

    session_type = ResidentBasketSession

    def __init__(self, engine, *, max_attempts=None, blocks=None, defer_score_validation=True):
        if not isinstance(defer_score_validation, bool):
            raise ValueError('defer_score_validation must be bool')
        config, state = engine.config, engine.state
        if config.requires_stock_basket:
            raise ValueError("Stock experiments require the native Rust basket, not the CUDA prototype")
        g, f, n = config.goods, config.acquaintances, config.population
        if (not config.experimental_session_replan_after_trade
                or config.experimental_session_candidate_depth != 1
                or config.experimental_session_disable_replan_cache
                or config.experimental_session_disable_offer_prefilter
                or config.experimental_session_replan_passes != 1):
            raise ValueError('Population owner requires a single depth-1 cached after-trade session')
        if config.active_acquaintances != f:
            raise ValueError('Resident population requires all configured contacts active')
        if not 1 <= f <= 256 or g*g*f > 8_000_000:
            raise ValueError('Population session exceeds the explicit friends/cell workspace budget')
        limit = g*f if max_attempts is None else max_attempts
        if not isinstance(limit, (int, np.integer)) or not 0 < limit <= 100000:
            raise ValueError('max_attempts must be an integer in [1, 100000]')
        # Validate on the import boundary, before publishing any device owner.
        arrays = {}
        def validate(name, value):
            if not isinstance(value, np.ndarray) or not value.flags.c_contiguous:
                raise ValueError(f'{name} must be a contiguous NumPy import array')
            if value.dtype.kind not in 'fib' or not np.isfinite(value).all():
                raise ValueError(f'{name} must contain finite numeric values')
            arrays[name] = value
            return None
        _map_state(state, validate)
        required = {name: ((n, g), np.float32) for name in FIELDS}
        required.update(role=((n, g), np.int32), needs_level=((n,), np.float32),
            friend_id=((n, f), np.int32), friend_activity=((n, f), np.float32),
            friend_purchased=((n, f, g), np.float32), friend_sold=((n, f, g), np.float32),
            transparency=((n, f, g), np.float32), purchase_times=((n, g), np.int32),
            sales_times=((n, g), np.int32), **{
                'market.elastic_need': ((g,), np.float32),
                'market.periodic_tce_cost': ((g,), np.float32)})
        for name in ('purchased_last_period', 'sold_last_period', 'efficiency', 'produced_this_period',
                     'produced_last_period', 'previous_stock_limit', 'learned_efficiency', 'talent_mask',
                     'spoilage', 'reputation_product_experience', 'reputation_seller_activity',
                     'reputation_seller_breadth'):
            required[name] = ((n, g), np.float32)
        required['periodic_spoilage'] = ((n,), np.float32)
        required['market.periodic_spoilage'] = ((g,), np.float32)
        for name in ('average_price', 'recent_production', 'produced_this_period',
                     'previous_elastic_need', 'cost_of_tce_in_time', 'cost_of_spoilage_in_time'):
            required[f'market.{name}'] = ((g,), np.float32)
        for name in ('consumer_count', 'retailer_count', 'producer_count'):
            required[f'market.{name}'] = ((g,), np.int32)
        for name in ('period_time_debt', 'recent_needs_increment', 'time_remaining'):
            required[name] = ((n,), np.float32)
        required['period_failure'] = ((n,), np.bool_)
        required['timeout'] = ((n,), np.int32)
        for name in ('proposal_friend_slot', 'proposal_target_agent', 'proposal_need_good', 'proposal_offer_good'):
            required[f'trade.{name}'] = ((n,), np.int32)
        for name in ('proposal_quantity', 'proposal_score', 'accepted_quantity'):
            required[f'trade.{name}'] = ((n,), np.float32)
        required['trade.accepted_mask'] = ((n,), np.bool_)
        for name, (shape, dtype) in required.items():
            if arrays[name].shape != shape or arrays[name].dtype != dtype:
                raise ValueError(f'{name} must have shape {shape} and dtype {np.dtype(dtype)}')
        ids = state.friend_id
        ordered = np.sort(ids, axis=1)
        if (np.any(ids >= n) or np.any(ids == np.arange(n)[:, None])
                or np.any((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0))):
            raise ValueError('Duplicate/self/out-of-range contacts require an alias-aware workspace')
        capture = _empty_capture(config, int(limit))
        stage_params = np.array([config.cycle_time_budget, config.stock_limit_multiplier,
            config.max_needs_increase, config.max_needs_reduction, config.small_needs_increase,
            config.lifestyle_promotion_threshold, config.small_needs_reduction,
            config.switch_time, config.price_hike], np.float32)
        period_params = np.array([config.initial_efficiency, config.gifted_efficiency_floor,
            float(np.float32(config.stock_limit_multiplier)), config.activity_discount,
            config.stock_spoil_threshold, config.price_reduction, float(np.float32(config.price_hike)),
            config.price_leap, config.min_trade_quantity, config.max_stocklimit_decrease,
            config.max_stocklimit_increase, config.max_efficiency_downgrade, config.max_efficiency_upgrade,
            config.use_value_price_floor_fraction,
            -1. if config.legacy_price_floor is None else config.legacy_price_floor,
            config.initial_transparency, config.experimental_endogenous_standardization_strength,
            config.experimental_endogenous_standardization_need_power], np.float64)
        market_params = np.array([config.cycle_time_budget, config.activity_discount,
            config.price_demand_elasticity, config.max_rise_in_elastic_need,
            config.max_drop_in_elastic_need], np.float64)
        storage_rates = np.asarray(config.storage_spoilage_rates(), np.float32)
        storage_targets = np.asarray(config.storage_target_multipliers(), np.float32)
        standards = np.asarray(config.exchange_standardization_scores(), np.float32)
        if standards.shape != (g,):
            raise ValueError('Standardization scores must have one value per good')
        standards = np.clip(np.where(np.isfinite(standards), standards, 0), 0, 1).astype(np.float32)
        if (not np.isfinite(capture['arrays']['params']).all()
                or not np.isfinite(stage_params).all() or not np.isfinite(period_params).all()
                or not np.isfinite(market_params).all()
                or any(v.shape != (g,) or not np.isfinite(v).all() for v in (storage_rates, storage_targets))):
            raise ValueError('Session parameters must be finite')
        started = time.perf_counter()
        self.session = self.session_type(capture, blocks=blocks)
        self.cp = cp = self.session.cp
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.config = copy.deepcopy(config)
        self.population, self.goods, self.friends = n, g, f
        self.max_attempts = int(limit)
        self.defer_score_validation = defer_score_validation
        self.metadata = dict(cycle=engine.cycle, history=copy.deepcopy(engine.history))
        from .agent_wave_probe import COUNTERS
        self.counters = {name: getattr(engine, name) for name in COUNTERS}
        self.market_scalar_names = ('price_average', 'total_cost_of_tce_in_time',
            'total_cost_of_spoilage_in_time', 'total_stock_previous', 'losers')
        self.state_bytes = sum(value.nbytes for value in arrays.values())
        free, _ = cp.cuda.runtime.memGetInfo()
        if self.state_bytes > free * .9:
            raise MemoryError('Resident population would leave less than 10% device memory free')
        # The local session was allocated on the caller's stream. Complete its
        # import before handing it to our private, consistently ordered stream.
        cp.cuda.get_current_stream().synchronize()
        with self.stream:
            self.core = cp.asarray(np.stack([arrays[name] for name in FIELDS]))
            self.state = _map_state(state, lambda name, value:
                self.core[FIELDS.index(name)] if name in FIELDS else cp.asarray(value))
            self.standards = cp.asarray(standards)
            self.reciprocal = cp.empty(f, cp.int32)
            self.stage_totals = cp.zeros(5, cp.float64)
            self.stage_params = cp.asarray(stage_params)
            self.period_params = cp.asarray(period_params)
            self.storage_rates = cp.asarray(storage_rates)
            self.storage_targets = cp.asarray(storage_targets)
            self.cycle_counters = cp.asarray(np.array(list(self.counters.values()), np.float64))
            self.market_scalars = cp.asarray(np.array(
                [getattr(state.market, name) for name in self.market_scalar_names], np.float64))
            self.market_params = cp.asarray(market_params)
            self.market_costs = cp.empty((g, n), cp.float32)
            self.market_raw_prices = cp.empty(g, cp.float64)
            self.market_work = cp.empty(g, cp.float32)
        source = Path(__file__).parent / 'backend' / 'basket_population_kernel.cu'
        code = source.read_text(encoding='utf-8')
        self.kernel_hash = hashlib.sha256(code.encode()).hexdigest()
        options = ('--fmad=false', '--ftz=false', '--prec-div=true')
        self.kernels = {name: cp.RawKernel(code, f'population_{name}', options=options)
            for name in ('gather', 'quotes', 'scatter', 'publish_links')}
        stages_path = source.with_name('basket_population_stages.cu')
        stages_code = stages_path.read_text(encoding='utf-8')
        self.stages_hash = hashlib.sha256(stages_code.encode()).hexdigest()
        self.kernels.update({name: cp.RawKernel(stages_code, f'population_{name}', options=options)
            for name in ('prepare_consumption', 'produce_need', 'advance_surplus', 'finish_leisure')})
        period_code = source.with_name('basket_population_period.cu').read_text(encoding='utf-8')
        self.period_hash = hashlib.sha256(period_code.encode()).hexdigest()
        self.kernels.update({name: cp.RawKernel(period_code, f'population_{name}', options=options)
            for name in ('close_goods', 'fold_spoilage', 'close_transparency', 'refresh_reputation')})
        market_code = source.with_name('basket_population_market.cu').read_text(encoding='utf-8')
        self.market_hash = hashlib.sha256(market_code.encode()).hexdigest()
        self.kernels.update({name: cp.RawKernel(market_code, f'population_{name}', options=options)
            for name in ('market_costs', 'market_goods', 'market_close')})
        self._valid = True
        self.stats = dict(initialization_seconds=time.perf_counter()-started,
            state_bytes=self.state_bytes, state_upload_bytes=self.state_bytes,
            session_state_upload_bytes=0, session_state_download_bytes=0,
            control_download_bytes=0, export_bytes=0, sessions=0,
            exchange_seconds=0., completed_cycles=0,
            scope='authoritative population; complete cycles only via step, actor events are partial')

    def _require_valid(self):
        if not self._valid:
            raise RuntimeError('Device owner failed; re-import a known checkpoint before advancing/exporting')

    def _actor(self, actor):
        self._require_valid()
        if not isinstance(actor, (int, np.integer)) or not 0 <= actor < self.population:
            raise ValueError('Actor must be an in-range integer')
        return np.int32(actor)

    def prepare_consumption(self, actor):
        """Prepare one actor in turn, never all agents at a baseline barrier."""
        actor = self._actor(actor)
        s, c = self.state, self.config
        if not c.experimental_native_stage_math:
            raise ValueError('GPU preparation requires the selected Rust stage-math contract')
        try:
            with self.stream:
                self.kernels['prepare_consumption']((1,), (1,), (self.core,
                    s.purchased_last_period, s.sold_last_period, s.efficiency,
                    s.period_failure, s.period_time_debt, s.needs_level, s.recent_needs_increment,
                    s.market.elastic_need, self.stage_params, self.cycle_counters,
                    np.int32(self.population), np.int32(self.goods), actor,
                    np.int32(c.history), np.int32(c.basic_round_elastic)))
        except Exception:
            self._valid = False
            raise

    def produce_need(self, actor):
        """Produce remaining needs with Rust's f32 reduction and time budget."""
        actor = self._actor(actor)
        s = self.state
        if not self.config.experimental_native_stage_math:
            raise ValueError('GPU production requires the selected Rust stage-math contract')
        try:
            with self.stream:
                self.kernels['produce_need']((1,), (1,), (self.core, s.efficiency,
                    s.time_remaining, s.produced_this_period, s.timeout, self.cycle_counters,
                    np.int32(self.population), np.int32(self.goods), actor))
        except Exception:
            self._valid = False
            raise

    def advance_surplus(self, actor):
        """Native phase 2: remaining needs, failure, renewal, debt, surplus."""
        actor = self._actor(actor)
        self.produce_need(actor)
        s, c = self.state, self.config
        try:
            with self.stream:
                self.kernels['advance_surplus']((1,), (1,), (self.core, s.efficiency,
                    s.talent_mask, s.purchase_times, s.time_remaining, s.produced_this_period,
                    s.need, s.period_failure, s.period_time_debt, s.friend_id, s.friend_activity,
                    s.friend_purchased, s.friend_sold, s.transparency, self.stage_params,
                    self.cycle_counters, np.int32(self.population), np.int32(self.goods),
                    np.int32(self.friends), actor, np.uint64(max(c.seed, 0)),
                    np.uint64(self.metadata['cycle']), np.float32(c.initial_transparency)))
        except Exception:
            self._valid = False
            raise

    def close_actor(self, actor):
        """Native phase 4: debt/leisure, prices, learning, spoilage, memories."""
        actor = self._actor(actor)
        s, c = self.state, self.config
        if not c.experimental_native_stage_math:
            raise ValueError('GPU period closing requires the selected Rust stage-math contract')
        n, g, f = (np.int32(v) for v in (self.population, self.goods, self.friends))
        grid = ((self.goods+127)//128,)
        try:
            with self.stream:
                self.kernels['finish_leisure']((1,), (1,), (self.core, s.talent_mask,
                    s.time_remaining, s.period_time_debt, s.produced_this_period,
                    self.cycle_counters, n, g, actor))
                self.kernels['close_goods'](grid, (128,), (self.core, s.previous_stock_limit,
                    s.efficiency, s.learned_efficiency, s.talent_mask, s.produced_this_period,
                    s.produced_last_period, s.sold_last_period, s.purchased_last_period,
                    s.role, s.purchase_times, s.sales_times, s.spoilage, s.market.periodic_spoilage,
                    s.needs_level, s.market.elastic_need, self.storage_rates, self.storage_targets,
                    self.period_params, n, g, actor, np.int32(c.history)))
                self.kernels['fold_spoilage']((1,), (1,), (s.spoilage, s.periodic_spoilage, g, actor))
                self.kernels['close_transparency']((self.friends,), (128,), (self.core,
                    s.talent_mask, s.friend_id, s.friend_activity, s.friend_purchased, s.friend_sold,
                    s.transparency, s.reputation_product_experience, s.reputation_seller_activity,
                    s.reputation_seller_breadth, self.period_params, n, g, f, actor,
                    np.int32(c.history), np.uint64(self.metadata['cycle']),
                    np.int32(c.experimental_transparency_learning_mode == 'recent-count')))
                if c.experimental_endogenous_standardization_strength > 0:
                    self.kernels['refresh_reputation'](grid, (128,), (s.friend_id,
                        s.friend_purchased, s.friend_sold, s.reputation_product_experience,
                        s.reputation_seller_activity, s.reputation_seller_breadth, g, f, actor))
        except Exception:
            self._valid = False
            raise

    def run_sessions(self, agents, *, deal_type=1, attempt_chunk=128, threads=256):
        """Commit actor sessions in the supplied order, reading the live GPU state.

        Returns only integer proposed/accepted counts per actor. Volume totals
        remain on device until explicitly requested with exchange_totals().
        """
        self._require_valid()
        agents = list(agents)
        if deal_type not in (1, 2):
            raise ValueError('deal_type must be surplus (1) or consumption (2)')
        if any(not isinstance(a, (int, np.integer)) or not 0 <= a < self.population for a in agents):
            raise ValueError('Every actor must be an in-range integer')
        if (not isinstance(attempt_chunk, (int, np.integer)) or not 0 < attempt_chunk <= 512
                or not isinstance(threads, (int, np.integer)) or threads not in (64, 128, 256)):
            raise ValueError('Use a bounded chunk (1..512) and 64/128/256 threads')
        results, started = [], time.perf_counter()
        try:
            with self.stream:
                for actor in agents:
                    results.append(self._run_session(int(actor), deal_type, attempt_chunk, threads))
        except Exception:
            self._valid = False
            raise
        self.stats['exchange_seconds'] += time.perf_counter()-started
        return results

    def run_actor_events(self, events, *, attempt_chunk=128, threads=256, profile_actors=()):
        """Execute native phases 0..4 in caller order, without market closing.

        This is a diagnostic actor-stage sequence, not a completed cycle. All
        exchange/stage counters are accumulated with the native batch contract.
        It does not reset fields, advance cycle/history or create a checkpoint.
        """
        self._require_valid()
        events = list(events)
        c = self.config
        if (not c.experimental_native_stage_math or not c.experimental_agent_basket_planning
                or c.legacy_extra_demand_round or c.experimental_parallel_phenomenon_exchange
                or c.experimental_session_clearing_phenomenon_exchange or c.experimental_hybrid_batches):
            raise ValueError('Actor events require the sequential native basket contract without extra rounds')
        if any(not isinstance(event, (tuple, list)) or len(event) != 2
               or not isinstance(event[0], (int, np.integer)) or not 0 <= event[0] < self.population
               or not isinstance(event[1], (int, np.integer)) or not 0 <= event[1] <= 4 for event in events):
            raise ValueError('Every event must contain an in-range integer actor and phase (0..4)')
        if (not isinstance(attempt_chunk, (int, np.integer)) or not 0 < attempt_chunk <= 512
                or not isinstance(threads, (int, np.integer)) or threads not in (64, 128, 256)):
            raise ValueError('Use a bounded chunk (1..512) and 64/128/256 threads')
        profile_actors = set(profile_actors)
        if any(not isinstance(a, (int, np.integer)) or not 0 <= a < self.population for a in profile_actors):
            raise ValueError('Profiled actors must be in-range integers')
        if not events:
            return
        started = time.perf_counter()
        try:
            with self.stream:
                previous_counters = self.cycle_counters.copy()
                previous_totals = self.stage_totals.copy()
                self.cycle_counters.fill(0)
                self.stage_totals.fill(0)
                timings = []
                session_samples = []
                kernel_seconds_before = self.session.stats.get('kernel_dispatch_seconds', 0.)
                kernel_launches_before = self.session.stats.get('profiled_kernel_launches', 0)
                for actor, phase in events:
                    if actor in profile_actors:
                        begin, end = self.cp.cuda.Event(), self.cp.cuda.Event()
                        begin.record(self.stream)
                    if phase == 0:
                        self.prepare_consumption(actor)
                    elif phase in (1, 3):
                        self._run_session(int(actor), 2 if phase == 1 else 1, attempt_chunk, threads,
                            profile_samples=session_samples if actor in profile_actors else None)
                    elif phase == 2:
                        self.advance_surplus(actor)
                    else:
                        self.close_actor(actor)
                    if actor in profile_actors:
                        end.record(self.stream)
                        timings.append((phase, begin, end))
                for target, source in ((1, 0), (2, 1), (3, 2), (8, 3)):
                    self.cycle_counters[target:target+1] += self.stage_totals[source:source+1]
                self.cycle_counters += previous_counters
                self.stage_totals += previous_totals
                self.stream.synchronize()
                if timings:
                    samples, seconds = {}, {}
                    for phase, begin, end in timings:
                        samples[phase] = samples.get(phase, 0)+1
                        seconds[phase] = seconds.get(phase, 0.)+self.cp.cuda.get_elapsed_time(begin, end)/1000.
                    self.stats['profiled_phase_samples'] = samples
                    self.stats['phase_timeline_seconds'] = seconds
                    self.stats['phase_timeline_scope'] = 'sampled resident elapsed time; includes host gaps, not exclusive GPU busy time'
                if session_samples:
                    components = dict.fromkeys(('packing', 'scoring', 'search', 'publication'), 0.)
                    for markers, _ in session_samples:
                        for name, begin, end in zip(components, markers, markers[1:]):
                            components[name] += self.cp.cuda.get_elapsed_time(begin, end)/1000.
                    self.stats['session_component_timeline_seconds'] = components
                    self.stats['profiled_sessions'] = len(session_samples)
                    self.stats['profiled_session_launches'] = sum(count for _, count in session_samples)
                    self.stats['session_component_scope'] = 'sampled elapsed stream timeline including host gaps; not exclusive GPU busy time'
                    self.stats['sampled_kernel_dispatch_seconds'] = (
                        self.session.stats.get('kernel_dispatch_seconds', 0.)-kernel_seconds_before)
                    self.stats['sampled_kernel_launches'] = (
                        self.session.stats.get('profiled_kernel_launches', 0)-kernel_launches_before)
                    self.stats['kernel_dispatch_scope'] = ('CUDA-event intervals around individual kernel dispatches; '
                        'excludes control readback/host post-return, includes enqueue gaps; not pure hardware busy time')
        except Exception:
            self._valid = False
            raise
        self.stats['actor_events_seconds'] = self.stats.get('actor_events_seconds', 0.)+time.perf_counter()-started

    def reset_cycle(self):
        """Reset accounting, not baseline consumption, on the owner's stream."""
        self._require_valid()
        s, m = self.state, self.state.market
        try:
            with self.stream:
                s.time_remaining.fill(np.float32(self.config.cycle_time_budget))
                for name in ('periodic_spoilage', 'spoilage', 'need', 'produced_this_period',
                             'sold_this_period', 'purchased_this_period'):
                    getattr(s, name).fill(0)
                for name in ('active_friend_slot', 'active_friend_id', 'proposal_friend_slot',
                             'proposal_target_agent', 'proposal_need_good', 'proposal_offer_good'):
                    getattr(s.trade, name).fill(-1)
                for name in ('candidate_need_good', 'candidate_offer_good', 'proposal_quantity',
                             'proposal_score', 'accepted_mask', 'accepted_quantity'):
                    getattr(s.trade, name).fill(0)
                for name in ('produced_this_period', 'periodic_tce_cost', 'periodic_spoilage',
                             'cost_of_tce_in_time', 'cost_of_spoilage_in_time', 'consumer_count',
                             'retailer_count', 'producer_count'):
                    getattr(m, name).fill(0)
                self.market_scalars[1:3].fill(0)
                self.market_scalars[4:5].fill(0)
                self.cycle_counters.fill(0)
                self.stage_totals.fill(0)
        except Exception:
            self._valid = False
            raise

    def close_market(self):
        """Common cultural demand/market accounting after all ordered turns."""
        self._require_valid()
        s, m = self.state, self.state.market
        n, g = np.int32(self.population), np.int32(self.goods)
        try:
            with self.stream:
                self.kernels['market_costs'](((self.population*self.goods+127)//128,), (128,),
                    (s.produced_this_period, s.efficiency, self.market_costs, n, g))
                self.kernels['market_goods'](((self.goods+127)//128,), (128,),
                    (s.produced_this_period, self.market_costs, s.role, m.produced_this_period,
                     m.recent_production, m.average_price, m.elastic_need, m.consumer_count,
                     m.retailer_count, m.producer_count, self.market_raw_prices, n, g))
                self.kernels['market_close']((1,), (1,), (s.base_need, m.average_price,
                    m.recent_production, m.elastic_need, m.previous_elastic_need,
                    self.market_raw_prices, self.market_work, m.periodic_spoilage,
                    m.periodic_tce_cost, m.cost_of_spoilage_in_time, m.cost_of_tce_in_time,
                    s.period_time_debt, self.market_scalars, self.market_params, n, g))
        except Exception:
            self._valid = False
            raise

    def step(self, *, attempt_chunk=128, threads=256):
        """One complete serial basket cycle, with normal metrics/history.

        Economic updates stay on-device. Export once for the current CPU
        metrics and diagnostic top-k tie order; never use this snapshot for
        subsequent trade decisions or re-import the population.
        """
        self._require_valid()
        if (not self.config.use_exact_legacy_mechanics or self.config.experimental_disable_native_cycle_bridge
                or self.config.experimental_hybrid_consumption_stage or self.config.experimental_hybrid_surplus_stage):
            raise ValueError('Complete GPU cycles require the retained native serial basket contract')
        # Validate the contract/launch parameters before resetting any field.
        self.run_actor_events([], attempt_chunk=attempt_chunk, threads=threads)
        started = time.perf_counter()
        try:
            self.reset_cycle()
            self.run_actor_events([(a, p) for a in range(self.population) for p in range(5)],
                attempt_chunk=attempt_chunk, threads=threads)
            self.close_market()
            self.stream.synchronize()
            self.metadata['cycle'] += 1
            report = self.export_engine(include_history=False)
            # This ordering is diagnostic only when all F friends are active.
            # Keep NumPy's platform-specific argpartition/quicksort tie order.
            report._prepare_trade_frontier()
            snapshot = report.snapshot_metrics()
            with self.stream:
                self.state.trade.active_friend_slot[...] = self.cp.asarray(report.state.trade.active_friend_slot)
                self.state.trade.active_friend_id[...] = self.cp.asarray(report.state.trade.active_friend_id)
                self.market_scalars[3:4] = snapshot.stock_total
                self.stream.synchronize()
            self.metadata['history'].append(snapshot)
        except Exception:
            self._valid = False
            raise
        self.stats['completed_cycles'] += 1
        self.stats['cycle_seconds'] = self.stats.get('cycle_seconds', 0.)+time.perf_counter()-started
        return snapshot

    def _enqueue_session_prolog(self, actor, *, mark=lambda: None):
        gpu, s, d = self.session, self.state, self.session.device
        n, g, f = self.population, self.goods, self.friends
        dims = tuple(np.int32(v) for v in (n, g, f, actor))
        initial = np.float32(self.config.initial_transparency)
        cells = len(FIELDS)*(f+1)*g
        grid = ((cells+255)//256,)
        self.kernels['gather'](grid, (256,), (self.core, s.role, s.needs_level,
            s.friend_id, s.friend_sold, s.friend_purchased, s.friend_activity, s.transparency,
            s.purchase_times, s.sales_times, s.market.elastic_need, s.market.periodic_tce_cost,
            self.standards, *(d[name] for name in ('local', 'roles', 'levels', 'ids',
                'sold', 'purchased', 'activity', 'transparency', 'times', 'elastic', 'tce')),
            self.reciprocal, *dims, initial))
        packed = d['local'][len(FIELDS)*(f+1)*g:]
        self.kernels['quotes'](((packed.size+255)//256,), (256,), (self.core, s.role,
            s.friend_id, s.transparency, self.standards, self.reciprocal, packed, *dims, initial))
        mark()
        gpu.search._rebuild_scores(packed, validate_on_host=not self.defer_score_validation)
        if self.defer_score_validation:
            gpu.search.initialize_score_control(gpu.scratch['control'])
        else:
            gpu.scratch['control'].fill(0)
        mark()

    def _run_session(self, actor, deal_type, chunk, threads, *, profile_samples=None):
        gpu, s, d = self.session, self.state, self.session.device
        n, g, f = self.population, self.goods, self.friends
        dims = tuple(np.int32(v) for v in (n, g, f, actor))
        initial = np.float32(self.config.initial_transparency)
        grid = ((len(FIELDS)*(f+1)*g+255)//256,)
        markers = []
        def mark():
            if profile_samples is not None:
                event = self.cp.cuda.Event()
                event.record(self.stream)
                markers.append(event)
        mark()
        self._enqueue_session_prolog(actor, mark=mark)
        gpu.capture['deal_type'] = deal_type
        before = gpu.stats['host_launches']
        control = gpu.execute(attempt_chunk=chunk, threads=threads, profile_kernels=profile_samples is not None)
        mark()
        self.kernels['scatter'](grid, (256,), (self.core, s.purchase_times, s.sales_times,
            s.friend_sold, s.friend_purchased, s.friend_activity, s.market.periodic_tce_cost,
            *(d[name] for name in ('local', 'ids', 'times', 'sold', 'purchased', 'activity', 'tce')),
            *dims))
        t, scratch = s.trade, gpu.scratch
        self.kernels['publish_links']((1,), (1,), (s.friend_id, s.friend_activity,
            s.friend_purchased, s.friend_sold, s.transparency, self.reciprocal, d['ids'],
            scratch['control'], scratch['trace'], self.stage_totals,
            t.proposal_friend_slot, t.proposal_target_agent, t.proposal_need_good,
            t.proposal_offer_good, t.proposal_quantity, t.proposal_score, t.accepted_mask,
            t.accepted_quantity, np.int32(g), np.int32(f), np.int32(actor), np.int32(deal_type), initial))
        mark()
        if profile_samples is not None:
            profile_samples.append((markers, gpu.stats['host_launches']-before))
        self.stats['control_download_bytes'] += (0 if self.defer_score_validation else 4)+20*(gpu.stats['host_launches']-before)
        self.stats['sessions'] += 1
        return tuple(int(value) for value in control[:2])

    def exchange_totals(self):
        """Explicit compact reporting boundary, same five totals as native stage."""
        self._require_valid()
        try:
            with self.stream:
                result = self.cp.asnumpy(self.stage_totals)
        except Exception:
            self._valid = False
            raise
        return (int(result[0]), int(result[1]), float(result[2]), float(result[3]), int(result[4]))

    def export_state(self):
        """Explicit snapshot/oracle boundary; returns independent NumPy arrays.

        A partially executed stage is not a completed-cycle resume checkpoint.
        """
        self._require_valid()
        try:
            with self.stream:
                core = self.cp.asnumpy(self.core)
                result = _map_state(self.state, lambda name, value:
                    core[FIELDS.index(name)].copy() if name in FIELDS else self.cp.asnumpy(value))
                scalars = self.cp.asnumpy(self.market_scalars)
                for name, value in zip(self.market_scalar_names, scalars):
                    setattr(result.market, name, int(value) if name == 'losers' else float(value))
        except Exception:
            self._valid = False
            raise
        self.stats['export_bytes'] += self.state_bytes
        return result

    def export_engine(self, *, include_history=True):
        """Export explicit CPU validation/reporting state.

        Native session-stage calls return totals rather than update engine
        counters. This API does the same for exchange; preparation/production
        update their counters on-device. Only step advances cycle/history.
        """
        from .backend.numpy_backend import NumPyBackend
        from .engine import SimulationEngine
        engine = SimulationEngine(copy.deepcopy(self.config), NumPyBackend(), self.export_state())
        engine.cycle = self.metadata['cycle']
        engine.history = copy.deepcopy(self.metadata['history']) if include_history else []
        with self.stream:
            counters = self.cp.asnumpy(self.cycle_counters)
        for (name, original), value in zip(self.counters.items(), counters):
            setattr(engine, name, int(value) if isinstance(original, int) else float(value))
        return engine
