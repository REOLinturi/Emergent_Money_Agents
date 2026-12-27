"""Diagnostic cooperative grid sizes within the compiled kernel's occupancy."""
from __future__ import annotations

import numpy as np

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import ResidentBasketSession


class OccupancyGridSession(ResidentBasketSession):
    def __init__(self,capture,*,blocks=None,**kwargs):
        requested=capture['workspace']['goods'] if blocks is None else blocks
        if not isinstance(requested,(int,np.integer)) or isinstance(requested,bool) or requested<=0:
            raise ValueError('Cooperative grid must have a positive integer block count')
        super().__init__(capture,blocks=None,**kwargs)
        self.blocks=int(requested)
        self._validate_occupancy(256)

    def _validate_occupancy(self,threads):
        if getattr(self,'_occupancy_kernel',None) is not self.kernel:
            self.kernel.compile()
            cp=self.cp
            self._occupancy_sms=int(cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())['multiProcessorCount'])
            self._occupancy_limits={t:int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
                self.kernel.kernel.ptr,t,0))*self._occupancy_sms for t in (64,128,256)}
            self._occupancy_kernel=self.kernel
        if threads not in self._occupancy_limits or self.blocks>self._occupancy_limits[threads]:
            raise ValueError('Cooperative grid exceeds the actual compiled-kernel occupancy')

    def execute(self,*,attempt_chunk=128,threads=256,profile_kernels=False):
        self._validate_occupancy(threads)
        return super().execute(attempt_chunk=attempt_chunk,threads=threads,profile_kernels=profile_kernels)


class OccupancyGridBasketPopulation(ResidentBasketPopulation):
    """More resident row workers, not more simultaneous economic agent turns."""

    session_type=OccupancyGridSession

    def __init__(self,engine,**kwargs):
        super().__init__(engine,**kwargs)
        self.stats['cooperative_grid_blocks']=self.session.blocks
        self.stats['cooperative_grid_limits']=dict(self.session._occupancy_limits)
        self.stats['cooperative_grid_kernel_attributes']=self.session.kernel.attributes
