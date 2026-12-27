"""Exact ordered observation prefix checkpoints; computational trial only."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_probe_scratch import bind_trace_tail
from .basket_gpu_session import specialize_session_source


def observation_prefix_source(source):
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f'Expected one observation-prefix anchor: {old!r}')
        source=source.replace(old,new)

    edit('    unsigned char* supply, unsigned char* accept, Key* frontiers, Key* best, const unsigned int* deps) {',
        '    unsigned char* supply, unsigned char* accept, Key* frontiers, Key* best, const unsigned int* deps, unsigned int* observation_start) {')
    edit('    if(threadIdx.x==0) s.observation_valid[offer]=0;', '''    if(threadIdx.x==0) {
        const unsigned int first=(f/8)*8;
        observation_start[offer]=s.observation_valid[offer]?first:min(observation_start[offer],first);
        s.observation_valid[offer]=0;
    }''')
    edit('    const int cells=F*G;', '''    unsigned int* observation_start=(unsigned int*)(trace+(long long)max_attempts*10);
    double* observation_prefix=(double*)(observation_start+((G+1)/2)*2);
    const int prefix_groups=(F+7)/8+1;
    const int cells=F*G;''')
    edit('            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;', '''            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;
            observation_start[g]=0;
            for(int k=0;k<4;++k) observation_prefix[(long long)g*prefix_groups*4+k]=0.;''')
    old = '''                    int known=0,accepting=0;double volume=0.,tce=0.;
                    // Preserve Rust's ascending friend-slot reduction order.
                    for(int f=0;f<F;++f) if(ids[f]>=0) {
                        ++known;double v=observed_sold[f];volume+=v;
                        if(v>0.) {++accepting;tce+=observed_tce[f];}
                    }'''
    edit(old, '''                    const int first=observation_start[need];
                    double* prefixes=observation_prefix+(long long)need*prefix_groups*4;
                    const double* base=prefixes+(first/8)*4;
                    int known=(int)base[0],accepting=(int)base[1];
                    double volume=base[2],tce=base[3];
                    // Earlier slots did not change. Resume the SAME ascending
                    // f64 additions, never update totals by subtracting a delta.
                    for(int f=first;f<F;++f) {
                        if(ids[f]>=0) {
                            ++known;double v=observed_sold[f];volume+=v;
                            if(v>0.) {++accepting;tce+=observed_tce[f];}
                        }
                        if((f+1)%8==0 || f+1==F) {
                            double* out=prefixes+((f+8)/8)*4;
                            out[0]=known;out[1]=accepting;out[2]=volume;out[3]=tce;
                        }
                    }''')
    edit('                    own,supply,accept,frontiers,best,deps);',
        '                    own,supply,accept,frontiers,best,deps,observation_start);')
    return source


def install_observation_prefix(session):
    if session.rank_mode!='unsorted' or session.warp_rows:
        raise ValueError('Observation prefixes require normal unsorted block rows')
    path=Path(__file__).parent/'backend/basket_session_kernel.cu'
    source=specialize_session_source(bind_trace_tail(observation_prefix_source(path.read_text(encoding='utf-8')),session._attempt_capacity),
        session.goods,session.friends)
    session.kernel=session.cp.RawKernel(source,'basket_session',
        options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
        enable_cooperative_groups=True)
    aligned=((session.goods+1)//2)*8
    groups=(session.friends+7)//8+1
    size=aligned+session.goods*groups*4*8
    trace=session.cp.empty((session._attempt_capacity+(size+79)//80,10),session.cp.float64)
    session.scratch['trace']=trace
    tail=trace[session._attempt_capacity:].reshape(-1).view(session.cp.uint8)
    session.observation_start=tail[:session.goods*4].view(session.cp.uint32)
    session.observation_prefix=tail[aligned:size].view(session.cp.float64).reshape(session.goods,groups,4)
    session.observation_prefix_bytes=size
    session.source_hash=hashlib.sha256(source.encode()).hexdigest()


class ObservationPrefixBasketPopulation(ResidentBasketPopulation):
    def __init__(self,engine,**kwargs):
        super().__init__(engine,**kwargs)
        with self.stream:
            install_observation_prefix(self.session)
