"""Wide cooperative warp-row launches; explicit geometry trial only."""
from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import ResidentBasketSession, specialize_session_source
from .basket_gpu_warp_probe import compact_warp_source


def parallel_warp_observation_source(source):
    old='''                if(!dirty[need]) continue;
                double max_need=lane==0?s.maximum_need(need,deal):0.;'''
    if source.count(old)!=1 or source.count('    const int cells=F*G;')!=1:
        raise ValueError('Expected one parallel warp-observation anchor')
    source=source.replace('    const int cells=F*G;','''    const int cells=F*G;
    double* widened=trace+(long long)max_attempts*10;''')
    return source.replace(old,'''                if(!dirty[need]) continue;
                if(!observation_valid[need]) {
                    double* row_widened=widened+(long long)need*F*2;
                    for(int f=lane;f<F;f+=32) {
                        row_widened[2*f]=observation_count(sold[f*G+need]);
                        row_widened[2*f+1]=(double)raw_tce[f*G+need];
                    }
                    __syncwarp();
                    if(lane==0) {
                        int known=0,accepting=0;double volume=0.,tce=0.;
                        for(int f=0;f<F;++f) if(ids[f]>=0) {
                            ++known;double v=row_widened[2*f];volume+=v;
                            if(v>0.) {++accepting;tce+=row_widened[2*f+1];}
                        }
                        observations[4*need]=known;observations[4*need+1]=accepting;
                        observations[4*need+2]=volume;observations[4*need+3]=tce;
                        observation_valid[need]=1;
                    }
                    __syncwarp();
                }
                double max_need=lane==0?s.maximum_need(need,deal):0.;''')


class WideLaunch:
    """Translate the existing bounded controller's launch to a validated width."""

    def __init__(self,cp,kernel,threads,blocks):
        if not isinstance(threads,(int,np.integer)) or isinstance(threads,bool) or threads not in (512,1024):
            raise ValueError('Wide launch threads must be 512 or 1024')
        kernel.compile()
        sms=int(cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())['multiProcessorCount'])
        maximum=int(cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(kernel.kernel.ptr,threads,0))*sms
        if threads>kernel.attributes['max_threads_per_block'] or not 0<blocks<=maximum:
            raise ValueError('Wide grid exceeds actual compiled-kernel occupancy')
        self.kernel,self.threads,self.blocks,self.maximum=kernel,threads,blocks,maximum

    @property
    def attributes(self):
        return self.kernel.attributes

    def __call__(self,grid,block,args):
        if grid!=(self.blocks,) or block!=(256,):
            raise ValueError('Wide controller requires its validated grid and logical 256-thread launch')
        return self.kernel(grid,(self.threads,),args)


class WideWarpSession(ResidentBasketSession):
    def __init__(self,capture,*,blocks=None,wide_threads=1024,parallel_observations=False,**kwargs):
        if kwargs.get('rank_mode','unsorted')!='unsorted' or kwargs.get('warp_rows',False):
            raise ValueError('Wide session requires the normal unsorted source layout')
        if not isinstance(parallel_observations,bool):
            raise ValueError('parallel_observations must be bool')
        super().__init__(capture,blocks=4 if blocks is None else blocks,**kwargs)
        self.parallel_observations=parallel_observations
        self.install_width(wide_threads)

    def install_width(self,threads):
        if not isinstance(threads,(int,np.integer)) or isinstance(threads,bool) or threads not in (512,1024):
            raise ValueError('Wide launch threads must be 512 or 1024')
        path=Path(__file__).parent/'backend/basket_session_kernel.cu'
        source=compact_warp_source(path.read_text(encoding='utf-8'))
        if self.parallel_observations:
            source=bind_trace_tail(parallel_warp_observation_source(source),self._attempt_capacity)
        source=specialize_session_source(source,self.goods,self.friends)
        anchor='extern "C" __global__ void basket_session('
        if source.count(anchor)!=1:
            raise ValueError('Expected one wide launch-bounds anchor')
        # Let the compiler spill registers rather than silently launch a block
        # that cannot reside. Occupancy is checked again on the actual binary.
        source=source.replace(anchor,f'extern "C" __global__ __launch_bounds__({threads}) void basket_session(')
        kernel=self.cp.RawKernel(source,'basket_session',
            options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
            enable_cooperative_groups=True)
        # Reduction scratch stores one value per warp (at most 32), while
        # observation arrays are indexed by friend slots (at most 256).
        launcher=WideLaunch(self.cp,kernel,threads,self.blocks)
        self.kernel=launcher
        self.source_hash=hashlib.sha256(source.encode()).hexdigest()
        self.warp_rows=True
        self.wide_threads=threads
        self.wide_grid_limit=launcher.maximum
        self.wide_observation_bytes=0
        if self.parallel_observations:
            size=self.goods*self.friends*2*8
            self.scratch['trace']=self.cp.empty((self._attempt_capacity+(size+79)//80,10),self.cp.float64)
            self.wide_observation_bytes=size

    def execute(self,*,attempt_chunk=128,threads=256,profile_kernels=False):
        if threads!=256 or isinstance(threads,bool):
            raise ValueError('Wide probe controller uses logical 256 threads; actual width is explicit metadata')
        self.stats['actual_threads']=self.wide_threads
        self.stats['cooperative_grid_limit']=self.wide_grid_limit
        return super().execute(attempt_chunk=attempt_chunk,threads=threads,profile_kernels=profile_kernels)


class WideWarpBasketPopulation(ResidentBasketPopulation):
    session_type=WideWarpSession

    def __init__(self,engine,*,wide_threads=1024,blocks=4,parallel_observations=False,**kwargs):
        if not isinstance(wide_threads,(int,np.integer)) or isinstance(wide_threads,bool) or wide_threads not in (512,1024):
            raise ValueError('Wide launch threads must be 512 or 1024')
        if not isinstance(parallel_observations,bool):
            raise ValueError('parallel_observations must be bool')
        self.session_type=partial(WideWarpSession,wide_threads=wide_threads,parallel_observations=parallel_observations)
        super().__init__(engine,blocks=blocks,**kwargs)
        self.stats['wide_warp_threads']=wide_threads
        self.stats['wide_warp_grid_limit']=self.session.wide_grid_limit
        self.stats['wide_parallel_observations']=parallel_observations
