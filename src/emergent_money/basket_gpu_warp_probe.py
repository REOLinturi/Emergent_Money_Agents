"""Compact exhaustive warp-row scheduling, not parallel economic actors."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import specialize_session_source


def compact_warp_source(source):
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f'Unexpected compact warp anchor: {old}')
        source=source.replace(old,new)
    edit('''            if(v>0.) {++accepting; tce+=transparency[f*G+good];}
        }
    }
    __device__ double source''','''            if(v>0.) {++accepting; tce+=transparency[f*G+good];}
        }
        observations[4*good]=known;observations[4*good+1]=accepting;
        observations[4*good+2]=volume;observations[4*good+3]=tce;
        observation_valid[good]=1;
    }
    __device__ double source''')
    edit('''                    for(int local=lane;local<cells;local+=32) {
                        int f=local/G,offer=local%G;
                        if(!own[offer] || !supply[f*G+need] || !accept[local] || forbidden[need*G+offer]) continue;''','''                    for(int index=lane;index<(int)common[0];index+=32) {
                        const int local=common[index+1],f=local/G,offer=local%G;
                        if(!supply[f*G+need] || forbidden[need*G+offer]) continue;''')
    edit('''                for(int step=16;step>0;step/=2) chosen=min(chosen,__shfl_down_sync(0xffffffff,chosen,step));''',
        '''                chosen=warp_minimum(chosen);''')
    return source


class CompactWarpBasketPopulation(ResidentBasketPopulation):
    """One or a few cooperative blocks, with all need rows/options retained."""

    def __init__(self, engine, *, blocks=4, **kwargs):
        path=Path(__file__).parent/'backend/basket_session_kernel.cu'
        source=compact_warp_source(path.read_text(encoding='utf-8'))
        super().__init__(engine,blocks=blocks,**kwargs)
        source=specialize_session_source(source,self.goods,self.friends)
        self.session.kernel=self.cp.RawKernel(source,'basket_session',
            options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
            enable_cooperative_groups=True)
        self.session.source_hash=hashlib.sha256(source.encode()).hexdigest()
        self.session.warp_rows=True
        self.stats['compact_warp_rows']=True
        self.stats['compact_warp_blocks']=blocks
