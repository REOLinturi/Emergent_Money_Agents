"""Isolated host-submitted graph of ordered, device-indexed actor turns.

The economic kernels remain separate. Only their actor/cycle scalar arguments
are loaded from device control; failed turns cannot publish or start a new turn.
Never selected by production CLI dispatch.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import re
import time
from pathlib import Path

import numpy as np

from .basket_gpu_conditional_probe import SessionChunkGraph
from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import FIELDS
from .cuda_conditional_graph_probe import (AttributeValue, ConditionalParams,
    KernelParams, NodeParams, local_driver_api)


CONTROL_SOURCE = r'''
#include <cuda_runtime.h>
// turn: actor, exclusive end, failure, completed, pre-requested stop, chunks.
extern "C" __global__ void begin_turns(int *turn, cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle, turn[0] < turn[1] && !turn[2] && !turn[4]);
}
extern "C" __global__ void finish_turn(int *turn, cudaGraphConditionalHandle handle) {
    if (!turn[2]) { ++turn[0]; ++turn[3]; }
    cudaGraphSetConditional(handle, turn[0] < turn[1] && !turn[2] && !turn[4]);
}
extern "C" __global__ void clear_score_failure(unsigned int *invalid, const int *turn) {
    if (!turn[2]) *invalid = 0;
}
extern "C" __global__ void begin_turn_session(
        int *turn, const int *control, cudaGraphConditionalHandle handle, int limit) {
    if (!turn[2]) turn[5] = 0;
    if (!turn[2] && control[4]) turn[2] = 1;
    cudaGraphSetConditional(handle, !turn[2]);
}
extern "C" __global__ void continue_turn_session(
        int *turn, const int *control, cudaGraphConditionalHandle handle, int limit) {
    ++turn[5];
    if (control[4]) turn[2] = 1;
    if (!turn[2] && !control[2] && turn[5] >= limit) turn[2] = 2;
    cudaGraphSetConditional(handle, !turn[2] && !control[2]);
}
'''

KERNEL_SIGNATURE = re.compile(r'extern "C" __global__ void (\w+)\((.*?)\)\s*\{', re.S)


def device_index_source(source, *, actor_required=True):
    """Change argument loading only; reject unexpected kernel signatures."""
    positions = {}
    def replace(match):
        name, signature = match.groups()
        args = [a.strip() for a in signature.split(',')]
        actor = [i for i, a in enumerate(args) if a == 'const int actor']
        cycle = [i for i, a in enumerate(args) if a == 'const unsigned long long cycle']
        if (len(actor) != int(actor_required) or len(cycle) > 1 or name in positions
                or any('*turn' in a or '*cycle_state' in a for a in args)):
            raise ValueError('Unexpected device-index kernel signature')
        prelude = '\n    if (turn[2]) return;'
        if actor:
            args[actor[0]] = 'const int *turn'
            prelude += '\n    const int actor=turn[0];'
        else:
            args.append('const int *turn')
        if cycle:
            args[cycle[0]] = 'const unsigned long long *cycle_state'
            prelude += '\n    const unsigned long long cycle=*cycle_state;'
        positions[name] = (actor[0] if actor else None, cycle[0] if cycle else None)
        return f'extern "C" __global__ void {name}(\n    ' + ', '.join(args) + '\n) {' + prelude
    code = KERNEL_SIGNATURE.sub(replace, source)
    if not positions:
        raise ValueError('No device-index kernel signatures')
    return code, positions


class ActorTurnGraph(SessionChunkGraph):
    """One reusable graph and workspace, at most eight consecutive serial turns."""

    def __init__(self, owner, *, chunk, threads):
        self.cp, self.api, self.owner = owner.cp, local_driver_api(), owner
        self.stream = owner.stream
        self.graph, self.executable = ct.c_void_p(), ct.c_void_p()
        self.closed, self.owned_arguments = False, []
        self.chunk, self.threads = chunk, threads
        self.turn = self.cp.zeros(6, self.cp.int32)
        self.cycle = self.cp.zeros(1, self.cp.uint64)
        self.modules, self.positions, self.kernels = [], {}, {}
        self.source_hashes = {}
        options = ('--fmad=false', '--ftz=false', '--prec-div=true')
        folder = Path(__file__).parent / 'backend'
        for filename in ('basket_population_kernel.cu', 'basket_population_stages.cu',
                         'basket_population_period.cu', 'wave_score_kernel.cu'):
            code, positions = device_index_source((folder / filename).read_text(encoding='utf-8'),
                actor_required=filename != 'wave_score_kernel.cu')
            self.source_hashes[filename] = hashlib.sha256(code.encode()).hexdigest()
            module = self.cp.RawModule(code=code, options=options)
            self.modules.append(module)
            self.positions.update(positions)
            self.kernels.update({name: module.get_function(name) for name in positions})
        self.helper = self.cp.RawModule(code=CONTROL_SOURCE, options=('--std=c++17',),
            enable_cooperative_groups=True)
        self.helpers = {name: self.helper.get_function(name) for name in
            ('begin_turns', 'finish_turn', 'clear_score_failure',
             'begin_turn_session', 'continue_turn_session')}
        owner.session.kernel.compile()
        properties = self.cp.cuda.runtime.getDeviceProperties(self.cp.cuda.runtime.getDevice())
        self.occupancy_limit = int(self.cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
            owner.session.kernel.kernel.ptr, threads, 0)) * properties['multiProcessorCount']
        if owner.session.blocks > self.occupancy_limit:
            raise ValueError('Actor graph exceeds actual compiled cooperative occupancy')
        context = ct.c_void_p()
        self.api.call('cuCtxGetCurrent', ct.byref(context))
        if not context.value:
            raise RuntimeError('Actor graph requires a live driver context')
        self.context = context
        try:
            self.api.call('cuGraphCreate', ct.byref(self.graph), 0)
            outer = self.handle()
            init = self.add_kernel(self.graph, self.helpers['begin_turns'], (self.turn, outer), 1, 1)
            _, body = self.condition(self.graph, outer, [init])
            self.body, self.tail = body, []
            self.record_stage('prepare_consumption')
            self.session(2)
            self.record_stage('advance_surplus')
            self.session(1)
            self.record_stage('close_actor')
            self.enqueue(self.helpers['finish_turn'], (self.turn, outer), 1, 1)
            self.api.call('cuGraphInstantiateWithFlags', ct.byref(self.executable), self.graph, 0)
        except BaseException:
            self.close()
            raise

    def add_kernel(self, graph, kernel, arguments, blocks, threads, dependencies=()):
        values = []
        scalar_types = {np.dtype('int32'): ct.c_int32, np.dtype('int64'): ct.c_int64,
            np.dtype('uint64'): ct.c_uint64, np.dtype('float32'): ct.c_float}
        for argument in arguments:
            if isinstance(argument, self.cp.ndarray):
                values.append(ct.c_uint64(argument.data.ptr))
            elif isinstance(argument, np.generic) and argument.dtype in scalar_types:
                values.append(scalar_types[argument.dtype](argument.item()))
            elif isinstance(argument, ct.c_uint64):
                values.append(argument)
            else:
                raise TypeError('Unsupported actor graph parameter ABI')
        kernel.compile()
        pointers = (ct.c_void_p * len(values))(
            *(ct.cast(ct.pointer(value), ct.c_void_p) for value in values))
        # Retain device views as well as the raw addresses for the graph lifetime.
        self.owned_arguments.append((arguments, values, pointers, kernel))
        params = NodeParams()
        params.type = 0
        params.value.kernel = KernelParams(kernel.kernel.ptr, blocks, 1, 1,
            threads, 1, 1, 0, pointers, None, None, None)
        return self.add(graph, params, dependencies)

    def handle(self):
        handle = ct.c_uint64()
        self.api.call('cuGraphConditionalHandleCreate', ct.byref(handle),
            self.graph, self.context, 0, 1)
        return handle

    def condition(self, graph, handle, dependencies):
        params = NodeParams()
        params.type = 13
        params.value.conditional = ConditionalParams(handle.value, 1, 1, None, self.context)
        node = self.add(graph, params, dependencies)
        body = params.value.conditional.outputs[0]
        if not body:
            raise RuntimeError('Actor graph conditional body was not returned')
        return node, body

    def enqueue(self, kernel, arguments, blocks, threads):
        node = self.add_kernel(self.body, kernel, arguments, blocks, threads, self.tail)
        self.tail = [node]
        return node

    def population(self, name, grid, block, arguments):
        full_name = 'population_' + name
        actor, cycle = self.positions[full_name]
        args = list(arguments)
        args[actor] = self.turn
        if cycle is not None:
            args[cycle] = self.cycle
        return self.enqueue(self.kernels[full_name], tuple(args), grid[0], block[0])

    def record_stage(self, name):
        # Record the existing argument lists, rather than maintaining a second
        # implementation of stage/configuration dispatch. No kernel is executed.
        original = self.owner.kernels
        self.owner.kernels = {key: (lambda grid, block, args, key=key:
            self.population(key, grid, block, args)) for key in original}
        try:
            getattr(self.owner, name)(0)
        finally:
            self.owner.kernels = original

    def enqueue_scores(self, packed, deal):
        o, gpu = self.owner, self.owner.session
        self.enqueue(self.helpers['clear_score_failure'], (gpu.search._invalid, self.turn), 1, 1)
        self.enqueue(self.kernels['wave_score_keys'], (packed, gpu.search.keys, gpu.search._invalid,
            np.int32(o.goods), np.int32(o.friends), np.int64(0), np.int64(o.goods), self.turn),
            (gpu.search.keys.size+255)//256, 256)
        self.enqueue(self.kernels['wave_score_control'],
            (gpu.search._invalid, gpu.scratch['control'], self.turn), 1, 1)

    def session(self, deal):
        o, gpu, d = self.owner, self.owner.session, self.owner.session.device
        s, c = o.state, o.config
        dims = tuple(np.int32(v) for v in (o.population, o.goods, o.friends, 0))
        initial = np.float32(c.initial_transparency)
        cells = len(FIELDS)*(o.friends+1)*o.goods
        grid = ((cells+255)//256,)
        self.population('gather', grid, (256,), (o.core, s.role, s.needs_level,
            s.friend_id, s.friend_sold, s.friend_purchased, s.friend_activity, s.transparency,
            s.purchase_times, s.sales_times, s.market.elastic_need, s.market.periodic_tce_cost,
            o.standards, *(d[name] for name in ('local', 'roles', 'levels', 'ids',
                'sold', 'purchased', 'activity', 'transparency', 'times', 'elastic', 'tce')),
            o.reciprocal, *dims, initial))
        packed = d['local'][cells:]
        self.population('quotes', ((packed.size+255)//256,), (256,), (o.core, s.role,
            s.friend_id, s.transparency, o.standards, o.reciprocal, packed, *dims, initial))
        self.enqueue_scores(packed, deal)
        handle = self.handle()
        limit = (o.max_attempts+self.chunk-1)//self.chunk+1
        helper_args = (self.turn, gpu.scratch['control'], handle, np.int32(limit))
        self.enqueue(self.helpers['begin_turn_session'], helper_args, 1, 1)
        node, body = self.condition(self.body, handle, self.tail)
        scratch = gpu.scratch
        args = (gpu.keys, gpu.search.keys,
            *(d[name] for name in ('local', 'roles', 'levels', 'elastic', 'ids', 'sold',
                'purchased', 'activity', 'transparency', 'times', 'tce', 'params')),
            *(scratch[name] for name in ('forbidden', 'dirty', 'own', 'supply', 'accept',
                'frontiers', 'best', 'targets', 'target_valid', 'budget_sensitive',
                'observations', 'observation_valid', 'offer_dependencies', 'control', 'trace', 'totals')),
            *(np.int32(v) for v in (o.goods, o.friends, deal, c.history, c.experimental_session_pairwise_offer_exhaustion,
                o.max_attempts, self.chunk, gpu.rank_mode == 'sorted', gpu.warp_rows)))
        compute = self.add_kernel(body, gpu.kernel, args, gpu.blocks, self.threads)
        cooperative = AttributeValue()
        cooperative.cooperative = 1
        self.api.call('cuGraphKernelNodeSetAttribute', compute, 2, ct.byref(cooperative))
        self.add_kernel(body, self.helpers['continue_turn_session'], helper_args, 1, 1, [compute])
        self.tail = [node]
        self.population('scatter', grid, (256,), (o.core, s.purchase_times, s.sales_times,
            s.friend_sold, s.friend_purchased, s.friend_activity, s.market.periodic_tce_cost,
            *(d[name] for name in ('local', 'ids', 'times', 'sold', 'purchased', 'activity', 'tce')), *dims))
        t = s.trade
        self.population('publish_links', (1,), (1,), (s.friend_id, s.friend_activity,
            s.friend_purchased, s.friend_sold, s.transparency, o.reciprocal, d['ids'],
            scratch['control'], scratch['trace'], o.stage_totals,
            t.proposal_friend_slot, t.proposal_target_agent, t.proposal_need_good,
            t.proposal_offer_good, t.proposal_quantity, t.proposal_score, t.accepted_mask,
            t.accepted_quantity, np.int32(o.goods), np.int32(o.friends), np.int32(0), np.int32(deal), initial))

    def run(self, first, count, *, stop=False):
        if self.closed:
            raise RuntimeError('Actor graph is closed')
        if (isinstance(first, bool) or isinstance(count, bool)
                or not isinstance(first, (int, np.integer)) or not isinstance(count, (int, np.integer))
                or not 1 <= count <= 8 or not 0 <= first < first+count <= self.owner.population
                or not isinstance(stop, bool)):
            raise ValueError('Actor graph requires an in-range bounded serial batch')
        with self.owner.stream:
            self.turn.set(np.array([first, first+count, 0, 0, int(stop), 0], np.int32))
            self.cycle.set(np.array([self.owner.metadata['cycle']], np.uint64))
            self.launch()
            return self.cp.asnumpy(self.turn)


class ActorGraphBasketPopulation(ResidentBasketPopulation):
    """Experimental complete turns; other diagnostic partial phases unchanged."""

    graph_type = ActorTurnGraph

    def __init__(self, *args, actor_batch=1, **kwargs):
        if isinstance(actor_batch, bool) or not isinstance(actor_batch, int) or not 1 <= actor_batch <= 8:
            raise ValueError('actor_batch must be an integer in [1, 8]')
        if kwargs.get('defer_score_validation', True) is not True:
            raise ValueError('Actor graph requires device score validation')
        super().__init__(*args, **kwargs)
        self.actor_batch, self._actor_graph, self._graph_identity = actor_batch, None, None
        self._graph_config = repr(self.config)

    def close_graphs(self):
        if self._actor_graph is not None:
            self._actor_graph.close()
            self._actor_graph = None
            self._graph_identity = None

    def __del__(self):
        try:
            self.close_graphs()
        except BaseException:
            pass

    def run_actor_events(self, events, *, attempt_chunk=128, threads=256, profile_actors=()):
        events = list(events)
        # Reuse the ordinary validation before recording/enqueuing any mutation.
        super().run_actor_events([], attempt_chunk=attempt_chunk, threads=threads, profile_actors=profile_actors)
        if repr(self.config) != self._graph_config:
            raise ValueError('Re-import changed configuration before recording actor graphs')
        if (not isinstance(self.max_attempts, (int, np.integer)) or isinstance(self.max_attempts, bool)
                or not 0 < self.max_attempts <= self.session._attempt_capacity):
            raise ValueError('Actor graph attempt budget must fit its allocated trace capacity')
        if not events:
            return
        if any(not isinstance(e, (tuple, list)) or len(e) != 2
               or not isinstance(e[0], (int, np.integer)) or not 0 <= e[0] < self.population
               or not isinstance(e[1], (int, np.integer)) or not 0 <= e[1] <= 4 for e in events):
            raise ValueError('Every event must contain an in-range integer actor and phase (0..4)')
        events = [tuple(e) for e in events]
        full = (len(events)%5 == 0 and all(
            events[i:i+5] == [(events[i][0], p) for p in range(5)] for i in range(0, len(events), 5)))
        if not full:
            return super().run_actor_events(events, attempt_chunk=attempt_chunk, threads=threads,
                profile_actors=profile_actors)
        if profile_actors:
            raise ValueError('Actor graph is not individually kernel-profiled')
        agents = [event[0] for event in events[::5]]
        if any(isinstance(a, bool) or not isinstance(a, (int, np.integer)) or not 0 <= a < self.population for a in agents):
            raise ValueError('Every actor must be an in-range integer')
        started = time.perf_counter()
        try:
            with self.stream:
                self.session.kernel.compile()
                identity = (attempt_chunk, threads, self.max_attempts,
                    self.graph_type,
                    self.session.kernel.kernel.ptr, self.session.blocks,
                    self.session.keys.data.ptr, self.session.search.keys.data.ptr,
                    self.session.warp_rows, self.session.rank_mode)
                if self._graph_identity != identity:
                    self.close_graphs()
                    prepared = time.perf_counter()
                    self._actor_graph = self.graph_type(self, chunk=attempt_chunk, threads=threads)
                    self._graph_identity = identity
                    self.stats['actor_graph_prepare_seconds'] = self.stats.get('actor_graph_prepare_seconds', 0.) + time.perf_counter()-prepared
                previous_counters, previous_totals = self.cycle_counters.copy(), self.stage_totals.copy()
                self.cycle_counters.fill(0)
                self.stage_totals.fill(0)
                index = 0
                while index < len(agents):
                    count = 1
                    while (count < self.actor_batch and index+count < len(agents)
                           and agents[index+count] == agents[index]+count):
                        count += 1
                    launch_started = time.perf_counter()
                    control = self._actor_graph.run(agents[index], count)
                    self.stats['actor_graph_max_batch_seconds'] = max(
                        self.stats.get('actor_graph_max_batch_seconds', 0.), time.perf_counter()-launch_started)
                    self.stats['actor_graph_launches'] = self.stats.get('actor_graph_launches', 0)+1
                    self.stats['actor_graph_control_upload_bytes'] = self.stats.get('actor_graph_control_upload_bytes', 0)+32
                    self.stats['control_download_bytes'] += control.nbytes
                    if control[2] == 1:
                        raise FloatingPointError('NaN score: actor graph cannot publish a failed session')
                    if control[2] or control[3] != count:
                        raise RuntimeError('Actor graph stopped before completing its bounded turns')
                    self.stats['sessions'] += 2*count
                    index += count
                for target, source in ((1, 0), (2, 1), (3, 2), (8, 3)):
                    self.cycle_counters[target:target+1] += self.stage_totals[source:source+1]
                self.cycle_counters += previous_counters
                self.stage_totals += previous_totals
                self.stream.synchronize()
        except BaseException:
            self._valid = False
            raise
        self.stats['actor_events_seconds'] = self.stats.get('actor_events_seconds', 0.)+time.perf_counter()-started
