"""Isolated bounded device-side driver for the unchanged ordered actor phases.

Not production dispatch. Reuses the proven source bodies; only independent
indexing and kernel orchestration are transformed. Full cycles inherit the
resident owner's existing reset/market/reporting/checkpoint boundary.
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import numpy as np

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import FIELDS, specialize_session_source


# All entries are pointers, in the identical host/CUDA struct order. The owner
# keeps these allocations alive; no heuristic gains access to additional data.
TABLES = (
    ('core', 'float', 'core'), ('roles', 'int', 'state.role'),
    ('levels', 'float', 'state.needs_level'),
    ('purchased_last', 'float', 'state.purchased_last_period'),
    ('sold_last', 'float', 'state.sold_last_period'),
    ('efficiency', 'float', 'state.efficiency'),
    ('failure', 'unsigned char', 'state.period_failure'),
    ('debt', 'float', 'state.period_time_debt'),
    ('increment', 'float', 'state.recent_needs_increment'),
    ('elastic', 'float', 'state.market.elastic_need'),
    ('time_remaining', 'float', 'state.time_remaining'),
    ('produced', 'float', 'state.produced_this_period'),
    ('timeout', 'int', 'state.timeout'), ('counters', 'double', 'cycle_counters'),
    ('talent', 'float', 'state.talent_mask'),
    ('purchase_times', 'int', 'state.purchase_times'),
    ('sales_times', 'int', 'state.sales_times'), ('need', 'float', 'state.need'),
    ('ids', 'int', 'state.friend_id'), ('activity', 'float', 'state.friend_activity'),
    ('purchased', 'float', 'state.friend_purchased'),
    ('sold', 'float', 'state.friend_sold'), ('transparency', 'float', 'state.transparency'),
    ('stage_params', 'float', 'stage_params'),
    ('previous_limit', 'float', 'state.previous_stock_limit'),
    ('learned', 'float', 'state.learned_efficiency'),
    ('produced_last', 'float', 'state.produced_last_period'),
    ('spoilage', 'float', 'state.spoilage'),
    ('periodic_spoilage', 'float', 'state.periodic_spoilage'),
    ('market_spoilage', 'float', 'state.market.periodic_spoilage'),
    ('storage_rates', 'float', 'storage_rates'), ('storage_targets', 'float', 'storage_targets'),
    ('period_params', 'double', 'period_params'),
    ('experience', 'float', 'state.reputation_product_experience'),
    ('seller_activity', 'float', 'state.reputation_seller_activity'),
    ('seller_breadth', 'float', 'state.reputation_seller_breadth'),
    ('tce', 'float', 'state.market.periodic_tce_cost'), ('standards', 'float', 'standards'),
    ('stage_totals', 'double', 'stage_totals'),
    ('proposal_slot', 'int', 'state.trade.proposal_friend_slot'),
    ('proposal_peer', 'int', 'state.trade.proposal_target_agent'),
    ('proposal_need', 'int', 'state.trade.proposal_need_good'),
    ('proposal_offer', 'int', 'state.trade.proposal_offer_good'),
    ('proposal_quantity', 'float', 'state.trade.proposal_quantity'),
    ('proposal_score', 'float', 'state.trade.proposal_score'),
    ('accepted_mask', 'unsigned char', 'state.trade.accepted_mask'),
    ('accepted_quantity', 'float', 'state.trade.accepted_quantity'),
    ('local', 'float', 'session.device.local'),
    ('local_roles', 'int', 'session.device.roles'),
    ('local_levels', 'float', 'session.device.levels'),
    ('local_ids', 'int', 'session.device.ids'),
    ('local_sold', 'float', 'session.device.sold'),
    ('local_purchased', 'float', 'session.device.purchased'),
    ('local_activity', 'float', 'session.device.activity'),
    ('local_transparency', 'float', 'session.device.transparency'),
    ('local_times', 'int', 'session.device.times'),
    ('local_elastic', 'float', 'session.device.elastic'),
    ('local_tce', 'float', 'session.device.tce'),
    ('params', 'double', 'session.device.params'), ('reciprocal', 'int', 'reciprocal'),
    ('keys', 'unsigned long long', 'session.search.keys'),
    ('invalid', 'unsigned int', 'session.search._invalid'),
    ('forbidden', 'unsigned char', 'session.scratch.forbidden'),
    ('dirty', 'unsigned char', 'session.scratch.dirty'),
    ('own', 'unsigned char', 'session.scratch.own'),
    ('supply', 'unsigned char', 'session.scratch.supply'),
    ('accept', 'unsigned char', 'session.scratch.accept'),
    ('frontiers', 'unsigned long long', 'session.scratch.frontiers'),
    ('best', 'unsigned long long', 'session.scratch.best'),
    ('targets', 'double', 'session.scratch.targets'),
    ('target_valid', 'unsigned char', 'session.scratch.target_valid'),
    ('budget_sensitive', 'unsigned char', 'session.scratch.budget_sensitive'),
    ('observations', 'double', 'session.scratch.observations'),
    ('observation_valid', 'unsigned char', 'session.scratch.observation_valid'),
    ('dependencies', 'unsigned int', 'session.scratch.offer_dependencies'),
    ('control', 'int', 'session.scratch.control'),
    ('trace', 'double', 'session.scratch.trace'),
    ('totals', 'double', 'session.scratch.totals'),
)


def _device_function(source, name, *, index=False, slot=False):
    pattern = rf'extern "C" __global__ void {name}\((.*?)\)\s*\{{'
    matches = list(re.finditer(pattern, source, flags=re.DOTALL))
    if len(matches) != 1:
        raise ValueError(f'Expected one device-driver function anchor: {name}')
    match = matches[0]
    opening, depth, closing = match.end()-1, 1, match.end()
    while closing < len(source) and depth:
        depth += (source[closing] == '{') - (source[closing] == '}')
        closing += 1
    if depth:
        raise ValueError(f'Unbalanced device-driver function: {name}')
    body = source[opening+1:closing-1]
    params = match.group(1).rstrip()
    if index:
        expression = re.compile(r'    const (long long|int) i\s*=\s*'
            r'(?:\(long long\))?blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x;')
        found = list(expression.finditer(body))
        if len(found) != 1:
            raise ValueError(f'Expected one independent index anchor: {name}')
        kind = found[0].group(1)
        body = expression.sub(f'    const {kind} i = ({kind})resident_index;', body)
        params += ', const long long resident_index'
    if slot:
        anchor = '    const int f=blockIdx.x;'
        if body.count(anchor) != 1:
            raise ValueError(f'Expected one independent friend-slot anchor: {name}')
        body = body.replace(anchor, '    const int f=resident_slot;')
        params += ', const int resident_slot'
    function = f'__device__ void {name}({params}) {{{body}}}'
    return source[:match.start()] + function + source[closing:]


def actor_driver_source(goods, friends):
    backend = Path(__file__).parent / 'backend'
    filenames = ('basket_session_kernel.cu', 'basket_population_kernel.cu',
        'wave_score_kernel.cu', 'basket_population_stages.cu', 'basket_population_period.cu')
    sources = {name: (backend/name).read_text(encoding='utf-8') for name in filenames}
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in sources.items()}
    sources['basket_session_kernel.cu'] = _device_function(specialize_session_source(
        sources['basket_session_kernel.cu'], goods, friends), 'basket_session')
    name = 'basket_population_kernel.cu'
    for function in ('gather', 'quotes', 'scatter', 'publish_links'):
        sources[name] = _device_function(sources[name], f'population_{function}',
            index=function != 'publish_links')
    name = 'wave_score_kernel.cu'
    sources[name] = _device_function(sources[name], 'wave_score_keys', index=True)
    sources[name] = _device_function(sources[name], 'wave_score_control')
    name = 'basket_population_stages.cu'
    for function in ('prepare_consumption', 'produce_need', 'advance_surplus', 'finish_leisure'):
        sources[name] = _device_function(sources[name], f'population_{function}')
    name = 'basket_population_period.cu'
    for function in ('close_goods', 'fold_spoilage', 'close_transparency', 'refresh_reputation'):
        sources[name] = _device_function(sources[name], f'population_{function}',
            slot=function == 'close_transparency')
    header = 'struct DeviceTables {\n' + '\n'.join(
        f'    {kind}* {field};' for field, kind, _ in TABLES) + '\n};\n'
    header += f'static_assert(sizeof(DeviceTables)=={8*len(TABLES)}, "Device pointer table layout");\n'
    wrapper = (backend/'basket_actor_driver.cu').read_text(encoding='utf-8')
    if wrapper.count('    // ACTUAL_DIMENSIONS') != 1:
        raise ValueError('Missing actor-driver dimension anchor')
    wrapper = wrapper.replace('    // ACTUAL_DIMENSIONS',
        f'    const int G={int(goods)}, F={int(friends)};')
    hashes['basket_actor_driver.cu'] = hashlib.sha256((backend/'basket_actor_driver.cu').read_bytes()).hexdigest()
    return '\n'.join(sources[name] for name in filenames) + '\n' + header + wrapper, hashes


def _pointer_table(owner):
    dtypes = dict(float=np.dtype('float32'), double=np.dtype('float64'), int=np.dtype('int32'),
        **{'unsigned int': np.dtype('uint32'), 'unsigned long long': np.dtype('uint64')})
    pointers = []
    for field, kind, path in TABLES:
        value = owner
        for part in path.split('.'):
            value = value[part] if isinstance(value, dict) else getattr(value, part)
        good = (value.dtype.kind in 'bu' and value.dtype.itemsize == 1 if kind == 'unsigned char'
            else value.dtype == dtypes[kind])
        if not good or not value.flags.c_contiguous:
            raise ValueError(f'Unexpected actor-driver pointer layout: {field}')
        pointers.append(value.data.ptr)
    return np.asarray(pointers, np.uint64)


class DeviceActorBasketPopulation(ResidentBasketPopulation):
    """Diagnostic source-preserving actor driver, never a market-clearing wave."""

    def __init__(self, engine, *, batch_actors=1, session_chunk_budget=4, **kwargs):
        if isinstance(batch_actors, (bool, np.bool_)) or not isinstance(
                batch_actors, (int, np.integer)) or not 1 <= batch_actors <= 8:
            raise ValueError('Use a bounded actor launch (1..8); qualify duration before increasing')
        if not kwargs.get('defer_score_validation', True):
            raise ValueError('Device actor driver requires device score validation')
        if isinstance(session_chunk_budget, (bool, np.bool_)) or not isinstance(
                session_chunk_budget, (int, np.integer)) or not 1 <= session_chunk_budget <= 8:
            raise ValueError('Use a bounded device session chunk budget (1..8)')
        super().__init__(engine, **kwargs)
        self.batch_actors = int(batch_actors)
        self.session_chunk_budget = int(session_chunk_budget)
        source, self.driver_source_hashes = actor_driver_source(self.goods, self.friends)
        self.driver_hash = hashlib.sha256(source.encode()).hexdigest()
        self.driver = self.cp.RawKernel(source, 'population_actor_events',
            options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
            enable_cooperative_groups=True)
        with self.stream:
            self.device_tables = self.cp.asarray(_pointer_table(self))
            # Five control ints, alignment padding, then two uint64 timers.
            # One compact readback avoids another host synchronization.
            self.driver_progress = self.cp.zeros(10, self.cp.int32)
            self.driver_dispatch_times = self.driver_progress[6:].view(self.cp.uint64)
            self.driver_continuation = self.cp.full(1, -1, self.cp.int32)
        self.stats.update(device_driver_host_launches=0, device_driver_session_calls=0,
            device_driver_event_upload_bytes=0, device_driver_max_dispatch_seconds=0.,
            device_driver_max_kernel_seconds=0.,
            device_driver_yields=0, device_driver_session_chunk_budget=self.session_chunk_budget,
            device_driver_timing_scope='CUDA events include enqueue gaps; globaltimer interval '
                'excludes host enqueue gaps but includes device preemption; observational, not simulation time')

    def run_actor_events(self, events, *, attempt_chunk=128, threads=256, profile_actors=()):
        events = list(events)
        # The parent validates the same economic/launch contract before any
        # state mutation. It has no work to execute for an empty schedule.
        super().run_actor_events([], attempt_chunk=attempt_chunk, threads=threads,
            profile_actors=profile_actors)
        if profile_actors:
            raise ValueError('Use the direct owner for separated phase profiling')
        if any(not isinstance(e, (tuple, list)) or len(e) != 2
               or not isinstance(e[0], (int, np.integer)) or not 0 <= e[0] < self.population
               or not isinstance(e[1], (int, np.integer)) or not 0 <= e[1] <= 4 for e in events):
            raise ValueError('Every event must contain an in-range integer actor and phase (0..4)')
        if not events:
            return
        self.driver.compile()
        if threads > self.driver.max_threads_per_block:
            raise ValueError('Driver resource budget cannot support this thread count')
        self.stats['device_driver_attributes'] = self.driver.attributes
        started = time.perf_counter()
        try:
            with self.stream:
                schedule = self.cp.asarray(np.asarray(events, np.int32))
                self.stats['device_driver_event_upload_bytes'] += schedule.nbytes
                previous_counters, previous_totals = self.cycle_counters.copy(), self.stage_totals.copy()
                self.cycle_counters.fill(0)
                self.stage_totals.fill(0)
                self.driver_continuation.fill(-1)
                first = 0
                while first < len(events):
                    count = min(5*self.batch_actors, len(events)-first)
                    begin, end = self.cp.cuda.Event(), self.cp.cuda.Event()
                    begin.record(self.stream)
                    self.driver((self.session.blocks,), (threads,), (self.device_tables, schedule,
                        np.int32(first), np.int32(count), np.int32(self.population),
                        np.int32(self.goods), np.int32(self.friends), np.int32(self.config.history),
                        np.int32(self.config.basic_round_elastic),
                        np.int32(self.config.experimental_transparency_learning_mode == 'recent-count'),
                        np.int32(self.config.experimental_endogenous_standardization_strength > 0),
                        np.uint64(max(self.config.seed, 0)), np.uint64(self.metadata['cycle']),
                        np.float32(self.config.initial_transparency), np.int32(self.max_attempts),
                        np.int32(attempt_chunk), np.int32(self.config.experimental_session_pairwise_offer_exhaustion),
                        np.int32(self.session_chunk_budget), self.driver_continuation,
                        self.driver_progress, self.driver_dispatch_times))
                    end.record(self.stream)
                    progress = self.cp.asnumpy(self.driver_progress)
                    device_times = progress[6:].view(np.uint64)
                    elapsed = self.cp.cuda.get_elapsed_time(begin, end)/1000.
                    kernel_seconds = (int(device_times[1])-int(device_times[0]))*1e-9
                    self.stats['device_driver_max_dispatch_seconds'] = max(
                        self.stats['device_driver_max_dispatch_seconds'], elapsed)
                    if kernel_seconds > self.stats['device_driver_max_kernel_seconds']:
                        self.stats['device_driver_max_kernel_seconds'] = kernel_seconds
                        self.stats['device_driver_peak_schedule'] = dict(first=first, count=count,
                            first_actor=int(events[first][0]), first_phase=int(events[first][1]),
                            completed_events=int(progress[3]), session_calls=int(progress[4]))
                    self.stats['device_driver_host_launches'] += 1
                    self.stats['device_driver_session_calls'] += int(progress[4])
                    self.stats['control_download_bytes'] += progress.nbytes
                    if progress[0]:
                        self.session._ready = False
                        raise FloatingPointError(f'NaN score: device actor {progress[1]}, phase {progress[2]}')
                    if not 0 <= progress[3] <= count or (progress[3] == 0 and progress[4] == 0):
                        raise RuntimeError('Device driver made no progress in the bounded event schedule')
                    if progress[3] < count:
                        self.stats['device_driver_yields'] += 1
                    first += int(progress[3])
                for target, source in ((1, 0), (2, 1), (3, 2), (8, 3)):
                    self.cycle_counters[target:target+1] += self.stage_totals[source:source+1]
                self.cycle_counters += previous_counters
                self.stage_totals += previous_totals
                self.stream.synchronize()
        except Exception:
            self._valid = False
            raise
        self.stats['sessions'] += sum(phase in (1, 3) for _, phase in events)
        self.stats['actor_events_seconds'] = self.stats.get('actor_events_seconds', 0.)+time.perf_counter()-started
