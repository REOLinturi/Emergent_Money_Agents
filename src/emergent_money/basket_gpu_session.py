"""Isolated, device-resident one-actor exchange/replan experiment.

No production dispatch, population-wide scheduling or top-k approximation.
Outputs are owned local state and a diagnostic trace, never an implicit commit
to an engine. Dyadic link registration/publication remains a separate gate.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from .basket_gpu_resident import GpuResidentBasket
from .agent_wave_gpu import validate_packed

FIELDS = ('stock', 'need', 'base_need', 'stock_limit', 'purchase_price', 'sales_price',
    'recent_production', 'recent_sales', 'recent_purchases', 'recent_inventory_inflow',
    'sold_this_period', 'purchased_this_period', 'recent_purchase_value',
    'recent_sales_value', 'recent_inventory_inflow_value', 'sum_period_purchase_value',
    'sum_period_sales_value')


def specialize_session_source(source, goods, friends):
    """Freeze array strides, not the economic choice set or parameter values."""
    if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v <= 0
           for v in (goods, friends)):
        raise ValueError('Specialized dimensions must be positive integers')
    signature = '    int G, int F, int deal, int history, int pairwise, int max_attempts, int chunk,'
    body = '    cg::grid_group grid=cg::this_grid();'
    if source.count(signature) != 1 or source.count(body) != 1:
        raise ValueError('Unexpected session dimension specialization anchors')
    source = source.replace(signature, signature.replace('int G, int F', 'int runtime_G, int runtime_F'))
    return source.replace(body, f'    const int G={int(goods)}, F={int(friends)};\n{body}')


def packed_input_arena(arrays):
    """One aligned transfer instead of separate transfers for tiny input arrays."""
    entries, size = [], 0
    for name, value in arrays.items():
        array = np.ascontiguousarray(value)
        size = (size+7)//8*8
        entries.append((name, array, size))
        size += array.nbytes
    arena = np.empty(size, np.uint8)
    layout = {}
    for name, array, offset in entries:
        arena[offset:offset+array.nbytes] = array.view(np.uint8).reshape(-1)
        layout[name] = (offset, array.nbytes, array.dtype, array.shape)
    return arena, layout


def capture_session(engine, agent, native, *, deal_type=1, max_attempts=None):
    """Copy only own/direct-partner fields; diagnostic capture is read-only."""
    config, state = engine.config, engine.state
    if config.requires_stock_basket:
        raise ValueError("Stock experiments require the native Rust basket, not the CUDA prototype")
    if deal_type not in (1, 2):
        raise ValueError('deal_type must be surplus (1) or consumption (2)')
    if (not config.experimental_session_replan_after_trade
            or config.experimental_session_candidate_depth != 1
            or config.experimental_session_disable_replan_cache
            or config.experimental_session_disable_offer_prefilter
            or config.experimental_session_replan_passes != 1):
        raise ValueError('Resident experiment requires a single depth-1 cached after-trade session')
    workspace = native.probe_basket_workspace(engine, agent)
    goods, friends = workspace['goods'], workspace['friends']
    ids = np.array(state.friend_id[agent], dtype=np.int32, copy=True)
    known = ids >= 0
    if len(np.unique(ids[known])) != known.sum() or np.any(ids[known] == agent):
        raise ValueError('Duplicate/self contacts require an alias-aware local workspace')
    rows = np.concatenate(([agent], np.where(known, ids, agent))).astype(np.int32)
    local = np.stack([getattr(state, name)[rows] for name in FIELDS]).astype(np.float32)
    roles = np.array(state.role[rows], dtype=np.int32, copy=True)
    levels = np.array(state.needs_level[rows], dtype=np.float32, copy=True)
    params = np.array([config.experimental_local_liquidity_stock_bias,
        config.experimental_local_liquidity_min_sales, config.experimental_aspirational_stock_target,
        config.experimental_exchange_media_reserve_bias,
        config.experimental_exchange_media_reserve_min_acceptance,
        config.experimental_exchange_media_reserve_bootstrap_floor,
        config.min_trade_quantity, config.trade_rounding_buffer], np.float64)
    limit = goods * friends if max_attempts is None else max_attempts
    if not isinstance(limit, (int, np.integer)) or not 0 < limit <= 100000:
        raise ValueError('max_attempts must be an integer in [1, 100000]')
    arrays = dict(local=local, roles=roles, levels=levels, ids=ids,
        elastic=np.array(state.market.elastic_need, dtype=np.float32, copy=True),
        sold=np.array(state.friend_sold[agent], dtype=np.float32, copy=True),
        purchased=np.array(state.friend_purchased[agent], dtype=np.float32, copy=True),
        activity=np.array(state.friend_activity[agent], dtype=np.float32, copy=True),
        transparency=np.array(state.transparency[agent], dtype=np.float32, copy=True),
        times=np.stack((state.purchase_times[rows], state.sales_times[rows])).astype(np.int32),
        tce=np.array(state.market.periodic_tce_cost, dtype=np.float32, copy=True),
        params=params)
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Resident inputs must be finite')
    return dict(workspace=workspace, arrays=arrays, rows=rows, agent=agent,
        deal_type=deal_type, max_attempts=int(limit), history=config.history,
        pairwise=bool(config.experimental_session_pairwise_offer_exhaustion))


class ResidentBasketSession:
    """Parallel local selection plus serial f64 planning and f32 commits on CUDA.

    Cooperative grid barriers preserve one binding trade at a time. Bounded
    launches leave interruption/reporting points without a per-trade host loop.
    """

    def __init__(self, capture, *, rank_mode='unsorted', blocks=None, warp_rows=False):
        if rank_mode not in ('unsorted', 'sorted'):
            raise ValueError('rank_mode must be unsorted or sorted')
        started = time.perf_counter()
        workspace = capture['workspace']
        if workspace['friends'] > 256:
            raise ValueError('Cooperative observation workspace supports at most 256 friends')
        self.search = GpuResidentBasket(workspace['packed'], workspace['goods'], workspace['friends'])
        self.cp, self.goods, self.friends = self.search.cp, workspace['goods'], workspace['friends']
        cp = self.cp
        self.rank_mode = rank_mode
        self.keys = cp.sort(self.search.keys, axis=1) if rank_mode == 'sorted' else self.search.keys
        properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
        if not properties.get('cooperativeLaunch', 0):
            raise RuntimeError('Resident session requires cooperative CUDA launch')
        source = Path(__file__).parent / 'backend' / 'basket_session_kernel.cu'
        code = specialize_session_source(source.read_text(encoding='utf-8'), self.goods, self.friends)
        self.file_source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        self.source_hash = hashlib.sha256(code.encode()).hexdigest()
        self.kernel = cp.RawKernel(code, 'basket_session',
            options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
            enable_cooperative_groups=True)
        self.local_shape = capture['arrays']['local'].shape
        arrays = dict(capture['arrays'])
        arrays['local'] = np.concatenate((arrays['local'].reshape(-1), workspace['packed']))
        host_arena, layout = packed_input_arena(arrays)
        self._layout = layout
        self.input_arena = cp.asarray(host_arena)
        self.device = {name: self.input_arena[offset:offset+size].view(dtype).reshape(shape)
            for name, (offset, size, dtype, shape) in layout.items()}
        cells = self.friends*self.goods
        aligned = (cells+3)//4*4
        self._supply_arena = cp.empty(aligned+(2*cells+1)*4, cp.uint8)
        self.scratch = dict(forbidden=cp.zeros((self.goods, self.goods), cp.uint8),
            dirty=cp.ones(self.goods, cp.uint8), own=cp.empty(self.goods, cp.uint8),
            supply=self._supply_arena[:cells].reshape(self.friends, self.goods),
            accept=cp.empty((self.friends, self.goods), cp.uint8),
            frontiers=cp.zeros(self.goods, cp.uint64), best=cp.full(self.goods, 2**64-1, cp.uint64),
            targets=cp.empty(self.goods, cp.float64), target_valid=cp.zeros(self.goods, cp.uint8),
            budget_sensitive=cp.zeros(self.goods, cp.uint8),
            observations=cp.empty((self.goods, 4), cp.float64),
            observation_valid=cp.zeros(self.goods, cp.uint8),
            offer_dependencies=cp.zeros((self.goods, self.goods), cp.uint32),
            control=cp.zeros(5, cp.int32), trace=cp.empty((capture['max_attempts'], 10), cp.float64),
            totals=cp.zeros(2, cp.float64))
        self.capture = capture
        self._attempt_capacity = capture['max_attempts']
        self._ready = True
        self.blocks = min(self.goods, properties['multiProcessorCount']) if blocks is None else blocks
        if not isinstance(self.blocks, int) or not 1 <= self.blocks <= properties['multiProcessorCount']:
            raise ValueError('blocks must fit the device cooperative launch budget')
        self.warp_rows = bool(warp_rows)
        self.stats = dict(initialization_seconds=time.perf_counter() - started,
            host_launches=0, execution_seconds=0.0, returned_bytes=0,
            input_bytes=host_arena.nbytes + workspace['packed'].nbytes,
            scope='one actor session; no engine publication or cycle speedup claim')

    def reset(self, capture):
        """Reuse a fixed-size workspace for another observed local session.

        Quotes are fully rescored; no previous actor's state/history survives.
        This removes allocations, not host capture or authoritative publication.
        """
        started = time.perf_counter()
        workspace = capture['workspace']
        if (workspace['goods'], workspace['friends']) != (self.goods, self.friends):
            raise ValueError('Workspace reuse requires the same goods/friends dimensions')
        if not 0 < capture['max_attempts'] <= self._attempt_capacity:
            raise ValueError('Workspace reuse cannot grow the attempt capacity')
        packed = validate_packed(workspace['packed'], 1, self.goods, self.friends)
        arrays = dict(capture['arrays'])
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError('Resident inputs must be finite')
        arrays['local'] = np.concatenate((arrays['local'].reshape(-1), packed.reshape(-1)))
        host_arena, layout = packed_input_arena(arrays)
        if layout != self._layout:
            raise ValueError('Workspace reuse requires the same input shapes/dtypes')
        self._ready = False
        self.input_arena.set(host_arena)
        local_size = int(np.prod(self.local_shape))
        self.search._rebuild_scores(self.device['local'][local_size:])
        self.keys = self.cp.sort(self.search.keys, axis=1) if self.rank_mode == 'sorted' else self.search.keys
        # The first kernel launch initializes all dynamic caches on-device.
        self.scratch['control'].fill(0)
        self.capture = capture
        self._ready = True
        self.stats = dict(initialization_seconds=time.perf_counter()-started,
            host_launches=0, execution_seconds=0., returned_bytes=0,
            input_bytes=host_arena.nbytes,
            scope='reused one actor workspace; no engine publication or cycle speedup claim')
        return self

    def _download_control(self):
        return self.cp.asnumpy(self.scratch['control'])

    def execute(self, *, attempt_chunk=128, threads=256, profile_kernels=False):
        """Execute without downloading local state; return compact launch control."""
        if not self._ready:
            raise RuntimeError('Resident workspace must be reset after a failed update')
        if not 0 < attempt_chunk <= 512 or threads not in (64, 128, 256):
            raise ValueError('Use a bounded chunk (1..512) and 64/128/256 threads')
        started = time.perf_counter()
        d, s, c = self.device, self.scratch, self.capture
        previous_launches = self.stats['host_launches']
        while True:
            arguments = (self.keys, self.search.keys,
                *(d[name] for name in ('local', 'roles', 'levels', 'elastic', 'ids', 'sold',
                    'purchased', 'activity', 'transparency', 'times', 'tce', 'params')),
                *(s[name] for name in ('forbidden', 'dirty', 'own', 'supply', 'accept',
                    'frontiers', 'best', 'targets', 'target_valid', 'budget_sensitive',
                    'observations', 'observation_valid',
                    'offer_dependencies', 'control', 'trace', 'totals')),
                np.int32(self.goods), np.int32(self.friends), np.int32(c['deal_type']),
                np.int32(c['history']), np.int32(c['pairwise']), np.int32(c['max_attempts']),
                np.int32(attempt_chunk), np.int32(self.rank_mode == 'sorted'),
                np.int32(self.warp_rows))
            if profile_kernels:
                begin, end = self.cp.cuda.Event(), self.cp.cuda.Event()
                begin.record()
            self.kernel((self.blocks,), (threads,), arguments)
            if profile_kernels:
                end.record()
            control = self._download_control()
            self.stats['host_launches'] += 1
            if profile_kernels:
                self.stats['kernel_dispatch_seconds'] = self.stats.get('kernel_dispatch_seconds', 0.) + (
                    self.cp.cuda.get_elapsed_time(begin, end)/1000.)
                self.stats['profiled_kernel_launches'] = self.stats.get('profiled_kernel_launches', 0)+1
            if control[4]:
                self._ready = False
                raise FloatingPointError('NaN score: cannot preserve Rust ordering')
            if control[2]:
                break
        self.stats['execution_seconds'] += time.perf_counter() - started
        self.stats['returned_bytes'] += control.nbytes * (self.stats['host_launches']-previous_launches)
        return control

    def run(self, *, attempt_chunk=128, threads=256, profile_kernels=False):
        control = self.execute(attempt_chunk=attempt_chunk, threads=threads, profile_kernels=profile_kernels)
        s = self.scratch
        # Return the diagnostic state with one contiguous transfer, not one
        # driver/synchronization boundary per small accounting array.
        host_arena = self.cp.asnumpy(self.input_arena)
        result = {}
        for name in ('local', 'sold', 'purchased', 'activity', 'times', 'tce'):
            offset, size, dtype, shape = self._layout[name]
            result[name] = host_arena[offset:offset+size].view(dtype).reshape(shape)
        result['local'] = result['local'][:np.prod(self.local_shape)].reshape(self.local_shape)
        result['trace'] = self.cp.asnumpy(s['trace'][:control[0]])
        result['totals'] = self.cp.asnumpy(s['totals'])
        result['control'] = control
        self.stats['returned_bytes'] += sum(value.nbytes for value in result.values())
        self.stats['download_bytes'] = (host_arena.nbytes + result['trace'].nbytes +
            result['totals'].nbytes + control.nbytes*self.stats['host_launches'])
        return result
