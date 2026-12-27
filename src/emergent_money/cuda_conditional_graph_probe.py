"""Bounded, non-economic conditional-graph capability/visibility litmus.

Uses CUfunction handles with the DRIVER API, not cudart's registered symbols.
Never imported by production execution. The host-compiled SDK ABI gate is
mandatory before constructing any graph. No simulation scheduling is present.
"""
from __future__ import annotations

import ctypes as ct
import os
import hashlib
import json
import subprocess
from pathlib import Path


class ConditionalParams(ct.Structure):
    _fields_ = [('handle', ct.c_uint64), ('type', ct.c_int),
                ('size', ct.c_uint), ('outputs', ct.POINTER(ct.c_void_p)),
                ('context', ct.c_void_p)]


class KernelParams(ct.Structure):
    _fields_ = [('function', ct.c_void_p), ('grid_x', ct.c_uint),
                ('grid_y', ct.c_uint), ('grid_z', ct.c_uint),
                ('block_x', ct.c_uint), ('block_y', ct.c_uint),
                ('block_z', ct.c_uint), ('shared', ct.c_uint),
                ('args', ct.POINTER(ct.c_void_p)), ('extra', ct.c_void_p),
                ('kernel', ct.c_void_p), ('context', ct.c_void_p)]


class NodeUnion(ct.Union):
    _fields_ = [('padding', ct.c_int64 * 29), ('conditional', ConditionalParams),
                ('kernel', KernelParams)]


class NodeParams(ct.Structure):
    _fields_ = [('type', ct.c_int), ('reserved', ct.c_int * 3),
                ('value', NodeUnion), ('tail', ct.c_int64)]


class AttributeValue(ct.Union):
    _fields_ = [('padding', ct.c_uint64 * 8), ('cooperative', ct.c_int)]


def expected_abi():
    return dict(pointer_size=ct.sizeof(ct.c_void_p), node_size=ct.sizeof(NodeParams),
        node_union_offset=NodeParams.value.offset, node_tail_offset=NodeParams.tail.offset,
        conditional_size=ct.sizeof(ConditionalParams),
        conditional_output_offset=ConditionalParams.outputs.offset,
        conditional_context_offset=ConditionalParams.context.offset,
        kernel_size=ct.sizeof(KernelParams), kernel_args_offset=KernelParams.args.offset,
        kernel_context_offset=KernelParams.context.offset,
        attribute_size=ct.sizeof(AttributeValue), conditional_type=13, while_type=1,
        cooperative_attribute=2, assign_default=1, cuda_version=12090)


def validate_abi(compiled):
    if compiled != expected_abi() or compiled['pointer_size'] != 8:
        raise ValueError('Installed SDK/driver-bridge ABI mismatch; no graph was created')


_LOCAL_ABI = None


def local_driver_api():
    """Compile output is required; no guessed-layout fallback or installation."""
    global _LOCAL_ABI
    root = Path(__file__).resolve().parents[2]
    header = root / '.venv/Lib/site-packages/nvidia/cuda_runtime/include/cuda.h'
    identity = hashlib.sha256(header.read_bytes()).hexdigest()
    if _LOCAL_ABI is None or _LOCAL_ABI[0] != identity:
        executable = root / 'tmp/cuda_conditional_graph_abi_20261005.exe'
        if not executable.is_file():
            raise RuntimeError('Build the isolated SDK host ABI gate first')
        abi = json.loads(subprocess.check_output([str(executable)], text=True))
        validate_abi(abi)
        _LOCAL_ABI = identity, abi
    return DriverAPI(_LOCAL_ABI[1])


SOURCE = r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
extern "C" __global__ void initialize_counter(
        int *state, int *payload, cudaGraphConditionalHandle handle) {
    state[0] = 0;
    state[4] = 0;
    cudaGraphSetConditional(handle, state[1] > 0 && !state[2]);
}
extern "C" __global__ void advance_counter(
        int *state, int *payload, cudaGraphConditionalHandle handle) {
    cg::grid_group grid = cg::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int size = gridDim.x * blockDim.x;
    int next = state[0] + 1;
    payload[tid] = next * (size + 1) + tid;
    grid.sync();
    if (tid == 0) {
        for (int i = 0; i < size; ++i) {
            if (payload[i] != next * (size + 1) + i) state[4] = 1;
        }
        state[0] = next;
        if (state[3] > 0 && next >= state[3]) state[4] = 2;
        if (next >= 128 && next < state[1]) state[4] = 3;
        cudaGraphSetConditional(handle, next < state[1] && next < 128
            && !state[2] && !state[4]);
    }
}
'''


class DriverAPI:
    """Narrow, checked SDK-12.9 driver interface; owns no runtime symbols."""

    def __init__(self, abi):
        validate_abi(abi)
        if os.name != 'nt':
            raise RuntimeError('This isolated ABI litmus is Windows x64 only')
        self.library = ct.WinDLL('nvcuda.dll')
        pointer = ct.c_void_p
        out = ct.POINTER(pointer)
        definitions = {
            'cuCtxGetCurrent': [out],
            'cuDriverGetVersion': [ct.POINTER(ct.c_int)],
            'cuGraphCreate': [out, ct.c_uint],
            'cuGraphConditionalHandleCreate': [ct.POINTER(ct.c_uint64), pointer,
                pointer, ct.c_uint, ct.c_uint],
            'cuGraphAddNode': [out, pointer, out, ct.c_size_t, ct.POINTER(NodeParams)],
            'cuGraphKernelNodeSetAttribute': [pointer, ct.c_int, ct.POINTER(AttributeValue)],
            'cuGraphInstantiateWithFlags': [out, pointer, ct.c_uint64],
            'cuGraphLaunch': [pointer, pointer],
            'cuGraphExecDestroy': [pointer],
            'cuGraphDestroy': [pointer],
            'cuGetErrorName': [ct.c_int, ct.POINTER(ct.c_char_p)],
        }
        self.functions = {}
        for name, args in definitions.items():
            function = getattr(self.library, name)
            function.argtypes, function.restype = args, ct.c_int
            self.functions[name] = function
        version = ct.c_int()
        self.call('cuDriverGetVersion', ct.byref(version))
        self.version = version.value

    def call(self, name, *args):
        result = self.functions[name](*args)
        if result:
            error = ct.c_char_p()
            self.functions['cuGetErrorName'](result, ct.byref(error))
            message = error.value.decode() if error.value else str(result)
            raise RuntimeError(f'{name}: {message} ({result})')


class CounterGraph:
    """One reusable graph with a bounded cooperative counter body, not agents."""

    def __init__(self, cp, api, *, blocks=1, threads=64):
        if (isinstance(blocks, bool) or isinstance(threads, bool)
                or not isinstance(blocks, int) or not isinstance(threads, int)):
            raise ValueError('Invalid litmus launch dimensions')
        if threads not in (64, 128, 256) or not isinstance(blocks, int) or blocks < 1:
            raise ValueError('Invalid litmus launch dimensions')
        self.cp, self.api = cp, api
        self.graph, self.executable = ct.c_void_p(), ct.c_void_p()
        self._arguments = []
        self.closed = False
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.module = cp.RawModule(code=SOURCE, options=('--std=c++17',),
                                   enable_cooperative_groups=True)
        self.init_kernel = self.module.get_function('initialize_counter')
        self.body_kernel = self.module.get_function('advance_counter')
        properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        if not properties.get('cooperativeLaunch', 0):
            raise RuntimeError('Device does not support cooperative launch')
        self.occupancy_limit = int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
            self.body_kernel.kernel.ptr, threads, 0)) * properties['multiProcessorCount']
        if blocks > self.occupancy_limit:
            raise ValueError('Cooperative litmus exceeds compiled occupancy')
        self.state = cp.zeros(5, cp.int32)
        self.payload = cp.zeros(blocks * threads, cp.int32)
        context = ct.c_void_p()
        api.call('cuCtxGetCurrent', ct.byref(context))
        if not context.value:
            raise RuntimeError('A live CuPy driver context is required')
        try:
            api.call('cuGraphCreate', ct.byref(self.graph), 0)
            self.handle = ct.c_uint64()
            api.call('cuGraphConditionalHandleCreate', ct.byref(self.handle),
                     self.graph, context, 0, 1)
            init = self._kernel(self.graph, self.init_kernel, blocks=1, threads=1)
            condition = NodeParams()
            condition.type = 13
            condition.value.conditional = ConditionalParams(
                self.handle.value, 1, 1, None, context)
            node = self._add(self.graph, condition, [init])
            body = condition.value.conditional.outputs[0]
            if not body:
                raise RuntimeError('Conditional body graph was not returned')
            body_node = self._kernel(body, self.body_kernel, blocks=blocks, threads=threads)
            attribute = AttributeValue()
            attribute.cooperative = 1
            api.call('cuGraphKernelNodeSetAttribute', body_node, 2, ct.byref(attribute))
            api.call('cuGraphInstantiateWithFlags', ct.byref(self.executable), self.graph, 0)
        except BaseException:
            self.close()
            raise

    def _add(self, graph, params, dependencies=()):
        node = ct.c_void_p()
        deps = (ct.c_void_p * len(dependencies))(*(d.value for d in dependencies))
        self.api.call('cuGraphAddNode', ct.byref(node), graph,
                      deps if dependencies else None, len(dependencies), ct.byref(params))
        return node

    def _kernel(self, graph, kernel, *, blocks, threads, handle=None, dependencies=()):
        values = [ct.c_uint64(self.state.data.ptr), ct.c_uint64(self.payload.data.ptr),
                  ct.c_uint64(self.handle.value if handle is None else handle.value)]
        pointers = (ct.c_void_p * len(values))(
            *(ct.cast(ct.pointer(value), ct.c_void_p) for value in values))
        self._arguments.append((values, pointers, kernel))
        params = NodeParams()
        params.type = 0
        params.value.kernel = KernelParams(kernel.kernel.ptr, blocks, 1, 1,
                                           threads, 1, 1, 0, pointers, None, None, None)
        return self._add(graph, params, dependencies)

    def run(self, goal, *, stop=False, failure_at=0):
        import numpy as np

        if self.closed:
            raise RuntimeError('Graph is closed')
        if isinstance(goal, bool) or not isinstance(goal, int) or not 0 <= goal <= 129:
            raise ValueError('Counter goal must be an integer in [0, 129]')
        if isinstance(failure_at, bool) or not isinstance(failure_at, int) or not 0 <= failure_at <= 128:
            raise ValueError('Invalid failure injection')
        host = np.array([-17, goal, bool(stop), failure_at, -17], np.int32)
        with self.stream:
            self.state.set(host, stream=self.stream)
            self.api.call('cuGraphLaunch', self.executable, ct.c_void_p(self.stream.ptr))
        self.stream.synchronize()
        return cp_to_host(self.cp, self.state), cp_to_host(self.cp, self.payload)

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

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def cp_to_host(cp, array):
    return cp.asnumpy(array)
