"""Omit unused quote/maximum trace fields; preserve economic replay records."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import ResidentBasketSession, specialize_session_source


TRACE_WRITES = '''                    double* event=trace+(long long)control[0]*10;
                    event[0]=need;event[1]=f;event[2]=offer;event[3]=reason;event[4]=score;
                    event[5]=maximum;event[6]=quantity;event[7]=ratio;event[8]=incoming;event[9]=outgoing;'''


def thin_trace_source(source):
    if source.count(TRACE_WRITES)!=1:
        raise ValueError('Expected one write-only attempt-trace anchor')
    return source.replace(TRACE_WRITES,'''                    double* event=trace+(long long)control[0]*10;
                    event[0]=need;event[1]=f;event[2]=offer;event[3]=reason;event[4]=score;
                    event[6]=quantity;event[7]=ratio;
                    // Replay uses 0..4,6,7. Omit only unused maximum/quote fields.''')


class ThinTraceSession(ResidentBasketSession):
    def __init__(self,capture,**kwargs):
        super().__init__(capture,**kwargs)
        path=Path(__file__).parent/'backend/basket_session_kernel.cu'
        source=specialize_session_source(thin_trace_source(path.read_text(encoding='utf-8')),
            self.goods,self.friends)
        self.kernel=self.cp.RawKernel(source,'basket_session',
            options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
            enable_cooperative_groups=True)
        self.source_hash=hashlib.sha256(source.encode()).hexdigest()
        self.stats['attempt_trace_fields']=(0,1,2,3,4,6,7)

    def run(self,**kwargs):
        raise RuntimeError('This probe does not expose complete attempt traces; use normal ResidentBasketSession.run')


class ThinTraceBasketPopulation(ResidentBasketPopulation):
    session_type=ThinTraceSession

    def __init__(self,engine,**kwargs):
        super().__init__(engine,**kwargs)
        self.stats['attempt_trace_fields']=(0,1,2,3,4,6,7)
