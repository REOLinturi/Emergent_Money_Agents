"""Independent guarded warp rows across a resource-checked cooperative grid.

This tests the tradeoff between lost GPU capacity in a single CTA and idle
barrier participants in the per-row grid. It does not parallelize actors.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation, ActorTurnGraph
from .basket_gpu_session import specialize_session_source
from .basket_gpu_single_cta_probe import single_cta_source


class WarpTeamLaunch:
    def __init__(self, kernel, blocks, threads):
        self._kernel, self.blocks, self.actual_threads = kernel, blocks, threads

    @property
    def kernel(self):
        return self._kernel.kernel

    @property
    def attributes(self):
        return self._kernel.attributes

    def compile(self):
        return self._kernel.compile()

    def __call__(self, grid, block, args):
        if grid != (self.blocks,) or block != (256,):
            raise ValueError('Warp-team controller requires its validated grid and logical 256 threads')
        return self._kernel(grid, (self.actual_threads,), args)


class WarpTeamTurnGraph(ActorTurnGraph):
    def add_kernel(self, graph, kernel, arguments, blocks, threads, dependencies=()):
        if isinstance(kernel, WarpTeamLaunch):
            if blocks != kernel.blocks or threads != 256:
                raise ValueError('Warp-team graph requires its validated grid and logical 256 threads')
            threads = kernel.actual_threads
        return super().add_kernel(graph, kernel, arguments, blocks, threads, dependencies)


class WarpTeamBasketPopulation(ActorGraphBasketPopulation):
    graph_type = WarpTeamTurnGraph

    def __init__(self, *args, team_blocks=64, team_threads=64, **kwargs):
        if (isinstance(team_blocks, bool) or not isinstance(team_blocks, int)
                or not 2 <= team_blocks <= 100):
            raise ValueError('Warp-team block count must be an integer in [2,100]')
        if (isinstance(team_threads, bool) or not isinstance(team_threads, int)
                or team_threads not in (64,128,256)):
            raise ValueError('Warp-team actual threads must be 64, 128 or 256')
        if ('blocks' in kwargs or kwargs.get('rank_mode', 'unsorted') != 'unsorted'
                or kwargs.get('warp_rows', False)):
            raise ValueError('Warp-team requires its explicit geometry and normal unsorted layout')
        super().__init__(*args, blocks=team_blocks, **kwargs)
        source = (Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code = specialize_session_source(single_cta_source(source), self.goods, self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            kernel = self.cp.RawKernel(code, 'basket_session',
                options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
                enable_cooperative_groups=True)
            kernel.compile()
            active = int(self.cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                kernel.kernel.ptr, team_threads, 0))
            sms = int(self.cp.cuda.runtime.getDeviceProperties(
                self.cp.cuda.runtime.getDevice())['multiProcessorCount'])
            if (kernel.attributes['max_threads_per_block'] < team_threads or
                    team_blocks > active*sms):
                raise ValueError('Warp-team grid exceeds actual compiled cooperative occupancy')
            self.session.kernel = WarpTeamLaunch(kernel, team_blocks, team_threads)
        self.session.source_hash = self.experimental_session_sha256
        self.session.warp_rows = True
        self.stats['warp_team_actual_threads'] = team_threads
        self.stats['warp_team_blocks'] = team_blocks
        self.stats['warp_team_actual_cooperative_grid_limit'] = active*sms

    def run_actor_events(self, events, *, attempt_chunk=128, threads=256, profile_actors=()):
        if isinstance(threads, bool) or threads != 256:
            raise ValueError('Warp-team controller requires logical 256 threads')
        return super().run_actor_events(events, attempt_chunk=attempt_chunk,
            threads=threads, profile_actors=profile_actors)

