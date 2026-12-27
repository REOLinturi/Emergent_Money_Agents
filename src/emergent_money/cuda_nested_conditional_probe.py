"""Tiny bounded nested counter graph; no agent heuristic or economic state."""
from __future__ import annotations

import ctypes as ct

from .cuda_conditional_graph_probe import CounterGraph, ConditionalParams, NodeParams, AttributeValue


SOURCE = r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
// State: completed outer, outer goal, inner count, inner goal, stop,
// injected failure outer/inner, status.
extern "C" __global__ void nested_initialize(
        int *state, int *payload, cudaGraphConditionalHandle handle) {
    state[0] = state[2] = state[7] = 0;
    cudaGraphSetConditional(handle, state[1] > 0 && !state[4]);
}
extern "C" __global__ void nested_begin_inner(
        int *state, int *payload, cudaGraphConditionalHandle handle) {
    state[2] = 0;
    cudaGraphSetConditional(handle, state[3] > 0 && !state[4] && !state[7]);
}
extern "C" __global__ void nested_inner(
        int *state, int *payload, cudaGraphConditionalHandle handle) {
    cg::grid_group grid = cg::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int size = gridDim.x * blockDim.x;
    int next = state[2] + 1;
    int epoch = state[0] * 128 + next;
    payload[tid] = epoch * (size + 1) + tid;
    grid.sync();
    if (tid == 0) {
        for (int i = 0; i < size; ++i) {
            if (payload[i] != epoch * (size + 1) + i) state[7] = 1;
        }
        state[2] = next;
        if (state[0] == state[5] && next >= state[6]) state[7] = 2;
        if (next >= 128 && next < state[3]) state[7] = 3;
        cudaGraphSetConditional(handle, next < state[3] && next < 128
            && !state[4] && !state[7]);
    }
}
extern "C" __global__ void nested_finish_outer(
        int *state, int *payload, cudaGraphConditionalHandle handle) {
    if (!state[7]) ++state[0];
    if (!state[7] && state[0] >= 4 && state[0] < state[1]) state[7] = 4;
    cudaGraphSetConditional(handle, state[0] < state[1] && state[0] < 4
        && !state[4] && !state[7]);
}
'''


class NestedCounterGraph(CounterGraph):
    def __init__(self, cp, api, *, blocks=1, threads=64):
        if (isinstance(blocks, bool) or not isinstance(blocks, int) or blocks < 1
                or isinstance(threads, bool) or not isinstance(threads, int)
                or threads not in (64, 128, 256)):
            raise ValueError('Invalid nested litmus launch dimensions')
        self.cp, self.api = cp, api
        self.graph, self.executable = ct.c_void_p(), ct.c_void_p()
        self._arguments, self.closed = [], False
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.module = cp.RawModule(code=SOURCE, options=('--std=c++17',),
            enable_cooperative_groups=True)
        kernels = {name: self.module.get_function('nested_' + name)
            for name in ('initialize', 'begin_inner', 'inner', 'finish_outer')}
        properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        if not properties.get('cooperativeLaunch', 0):
            raise RuntimeError('Device does not support cooperative launch')
        self.occupancy_limit = int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
            kernels['inner'].kernel.ptr, threads, 0)) * properties['multiProcessorCount']
        if blocks > self.occupancy_limit:
            raise ValueError('Nested litmus exceeds actual compiled occupancy')
        self.state, self.payload = cp.zeros(8, cp.int32), cp.zeros(blocks * threads, cp.int32)
        context = ct.c_void_p()
        api.call('cuCtxGetCurrent', ct.byref(context))
        if not context.value:
            raise RuntimeError('Nested litmus needs a live driver context')
        try:
            api.call('cuGraphCreate', ct.byref(self.graph), 0)
            self.handle, inner_handle = ct.c_uint64(), ct.c_uint64()
            for handle in (self.handle, inner_handle):
                api.call('cuGraphConditionalHandleCreate', ct.byref(handle), self.graph, context, 0, 1)
            initial = self._kernel(self.graph, kernels['initialize'], blocks=1, threads=1)
            outer_node, outer_body = self._condition(self.graph, self.handle, context, [initial])
            begin = self._kernel(outer_body, kernels['begin_inner'], blocks=1,
                threads=1, handle=inner_handle)
            inner_node, inner_body = self._condition(outer_body, inner_handle, context, [begin])
            compute = self._kernel(inner_body, kernels['inner'], blocks=blocks,
                threads=threads, handle=inner_handle)
            attribute = AttributeValue()
            attribute.cooperative = 1
            api.call('cuGraphKernelNodeSetAttribute', compute, 2, ct.byref(attribute))
            self._kernel(outer_body, kernels['finish_outer'], blocks=1, threads=1,
                dependencies=[inner_node])
            api.call('cuGraphInstantiateWithFlags', ct.byref(self.executable), self.graph, 0)
        except BaseException:
            self.close()
            raise

    def _condition(self, graph, handle, context, dependencies):
        params = NodeParams()
        params.type = 13
        params.value.conditional = ConditionalParams(handle.value, 1, 1, None, context)
        node = self._add(graph, params, dependencies)
        body = params.value.conditional.outputs[0]
        if not body:
            raise RuntimeError('Nested conditional body was not returned')
        return node, body

    def run(self, outer_goal, inner_goal, *, stop=False, failure_outer=-1, failure_inner=0):
        import numpy as np

        if self.closed:
            raise RuntimeError('Graph is closed')
        requests = (outer_goal, inner_goal, failure_outer, failure_inner)
        if any(isinstance(v, bool) or not isinstance(v, int) for v in requests):
            raise ValueError('Nested requests must be integers')
        if not (0 <= outer_goal <= 5 and 0 <= inner_goal <= 129
                and -1 <= failure_outer < 4 and 0 <= failure_inner <= 128):
            raise ValueError('Nested request exceeds the hard work budget')
        if failure_outer >= 0 and failure_inner < 1:
            raise ValueError('A failure step is required for failure injection')
        host = np.array([-17, outer_goal, -17, inner_goal, bool(stop),
            failure_outer, failure_inner, -17], np.int32)
        with self.stream:
            self.state.set(host, stream=self.stream)
            self.api.call('cuGraphLaunch', self.executable, ct.c_void_p(self.stream.ptr))
        self.stream.synchronize()
        return self.cp.asnumpy(self.state), self.cp.asnumpy(self.payload)
