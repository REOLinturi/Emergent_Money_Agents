"""Isolated conditional graph around unchanged bounded one-actor kernels.

This is only a session-loop prerequisite, NOT the proposed device-indexed
complete actor graph. No kernel source, phase order, trade or trace is changed.
Host interruption/control checks remain between at most four normal launches.
"""
from __future__ import annotations

import ctypes as ct
import time

import numpy as np

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import ResidentBasketSession
from .cuda_conditional_graph_probe import (NodeParams, KernelParams, ConditionalParams,
    AttributeValue, local_driver_api)


CONTROL_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ void begin_session_graph(
        const int *control, int *count, cudaGraphConditionalHandle handle, int limit) {
    *count = 0;
    // Execute once even for empty/failed control, like the ordinary wrapper.
    cudaGraphSetConditional(handle, 1);
}
extern "C" __global__ void continue_session_graph(
        const int *control, int *count, cudaGraphConditionalHandle handle, int limit) {
    ++*count;
    cudaGraphSetConditional(handle, !control[2] && !control[4] && *count < limit);
}
'''


class SessionChunkGraph:
    def __init__(self, session, arguments, *, threads, limit):
        self.cp, self.api = session.cp, local_driver_api()
        self.stream = self.cp.cuda.get_current_stream()
        self.graph, self.executable = ct.c_void_p(), ct.c_void_p()
        self.closed, self.owned_arguments = False, []
        self.counter = self.cp.zeros(1, self.cp.int32)
        self.helper = self.cp.RawModule(code=CONTROL_SOURCE,
            options=('--std=c++17',), enable_cooperative_groups=True)
        begin = self.helper.get_function('begin_session_graph')
        advance = self.helper.get_function('continue_session_graph')
        session.kernel.compile()
        properties = self.cp.cuda.runtime.getDeviceProperties(self.cp.cuda.runtime.getDevice())
        self.occupancy_limit = int(self.cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
            session.kernel.kernel.ptr, threads, 0)) * properties['multiProcessorCount']
        if session.blocks > self.occupancy_limit:
            raise ValueError('Conditional session exceeds actual compiled cooperative occupancy')
        context = ct.c_void_p()
        self.api.call('cuCtxGetCurrent', ct.byref(context))
        if not context.value:
            raise RuntimeError('Conditional session requires a live driver context')
        try:
            self.api.call('cuGraphCreate', ct.byref(self.graph), 0)
            handle = ct.c_uint64()
            self.api.call('cuGraphConditionalHandleCreate', ct.byref(handle),
                self.graph, context, 0, 1)
            helper_args = (session.scratch['control'], self.counter, handle, np.int32(limit))
            init = self.add_kernel(self.graph, begin, helper_args, 1, 1)
            params = NodeParams()
            params.type = 13
            params.value.conditional = ConditionalParams(handle.value, 1, 1, None, context)
            condition = self.add(self.graph, params, [init])
            body = params.value.conditional.outputs[0]
            if not body:
                raise RuntimeError('Conditional session body was not returned')
            compute = self.add_kernel(body, session.kernel, arguments, session.blocks, threads)
            cooperative = AttributeValue()
            cooperative.cooperative = 1
            self.api.call('cuGraphKernelNodeSetAttribute', compute, 2, ct.byref(cooperative))
            self.add_kernel(body, advance, helper_args, 1, 1, [compute])
            self.api.call('cuGraphInstantiateWithFlags', ct.byref(self.executable), self.graph, 0)
        except BaseException:
            self.close()
            raise

    def add(self, graph, params, dependencies=()):
        node = ct.c_void_p()
        deps = (ct.c_void_p * len(dependencies))(*(d.value for d in dependencies))
        self.api.call('cuGraphAddNode', ct.byref(node), graph,
            deps if dependencies else None, len(dependencies), ct.byref(params))
        return node

    def add_kernel(self, graph, kernel, arguments, blocks, threads, dependencies=()):
        values = []
        for argument in arguments:
            if isinstance(argument, self.cp.ndarray):
                values.append(ct.c_uint64(argument.data.ptr))
            elif isinstance(argument, np.int32):
                values.append(ct.c_int32(int(argument)))
            elif isinstance(argument, ct.c_uint64):
                values.append(argument)
            else:
                raise TypeError('Unsupported conditional kernel parameter ABI')
        pointers = (ct.c_void_p * len(values))(
            *(ct.cast(ct.pointer(value), ct.c_void_p) for value in values))
        self.owned_arguments.append((values, pointers, kernel))
        params = NodeParams()
        params.type = 0
        params.value.kernel = KernelParams(kernel.kernel.ptr, blocks, 1, 1,
            threads, 1, 1, 0, pointers, None, None, None)
        return self.add(graph, params, dependencies)

    def launch(self):
        if self.closed:
            raise RuntimeError('Conditional session graph is closed')
        stream = self.cp.cuda.get_current_stream()
        self.api.call('cuGraphLaunch', self.executable, ct.c_void_p(stream.ptr))
        self.stream = stream

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.stream.synchronize()
        finally:
            try:
                if self.executable.value:
                    self.api.call('cuGraphExecDestroy', self.executable)
                    self.executable = ct.c_void_p()
            finally:
                if self.graph.value:
                    self.api.call('cuGraphDestroy', self.graph)
                    self.graph = ct.c_void_p()


class ConditionalSession(ResidentBasketSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._graphs = {}
        self.graph_prepare_seconds = 0.

    def close_graphs(self):
        for graph in self._graphs.values():
            graph.close()
        self._graphs.clear()

    def __del__(self):
        try:
            self.close_graphs()
        except BaseException:
            pass

    def execute(self, *, attempt_chunk=128, threads=256, profile_kernels=False):
        if not self._ready:
            raise RuntimeError('Resident workspace must be reset after a failed update')
        if profile_kernels:
            raise ValueError('Graph-body kernel timing is not individually instrumented')
        if not 0 < attempt_chunk <= 512 or threads not in (64, 128, 256):
            raise ValueError('Use a bounded chunk (1..512) and 64/128/256 threads')
        d, s, c = self.device, self.scratch, self.capture
        arguments = (self.keys, self.search.keys,
            *(d[name] for name in ('local', 'roles', 'levels', 'elastic', 'ids', 'sold',
                'purchased', 'activity', 'transparency', 'times', 'tce', 'params')),
            *(s[name] for name in ('forbidden', 'dirty', 'own', 'supply', 'accept',
                'frontiers', 'best', 'targets', 'target_valid', 'budget_sensitive',
                'observations', 'observation_valid', 'offer_dependencies', 'control', 'trace', 'totals')),
            *(np.int32(v) for v in (self.goods, self.friends, c['deal_type'], c['history'],
                c['pairwise'], c['max_attempts'], attempt_chunk,
                self.rank_mode == 'sorted', self.warp_rows)))
        # Larger original chunks keep the original single-launch interruption bound.
        limit = 4 if attempt_chunk <= 128 else 1
        self.kernel.compile()
        identity = (self.kernel.kernel.ptr, self.blocks, threads, limit,
            *(a.data.ptr if isinstance(a, self.cp.ndarray) else int(a) for a in arguments))
        if identity not in self._graphs:
            prepared = time.perf_counter()
            if len(self._graphs) >= 2:
                self.close_graphs()
            self._graphs[identity] = SessionChunkGraph(self, arguments, threads=threads, limit=limit)
            self.graph_prepare_seconds += time.perf_counter() - prepared
        graph = self._graphs[identity]
        started = time.perf_counter()
        while True:
            graph.launch()
            control = self._download_control()
            self.stats['host_launches'] += 1
            self.stats['returned_bytes'] += control.nbytes
            if control[4]:
                self._ready = False
                raise FloatingPointError('NaN score: cannot preserve Rust ordering')
            if control[2]:
                break
        self.stats['execution_seconds'] += time.perf_counter() - started
        self.stats['graph_prepare_seconds'] = self.graph_prepare_seconds
        self.stats['graph_max_body_launches'] = limit
        self.stats['graph_count'] = len(self._graphs)
        self.stats['scope'] = 'bounded one-actor conditional session; graph preparation separate; not full-cycle speedup'
        return control


class ConditionalBasketPopulation(ResidentBasketPopulation):
    session_type = ConditionalSession
