"""Isolated exact table of acceptance fractions for one observed local session.

Contacts stay fixed during a session. Only integer k/K and its SAME f64 sqrt
are memoized; trade quantities, target invalidation and choice order are not.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_session import specialize_session_source


BREADTH_HELPERS = r'''
// known count, F+1 fractions, F+1 roots. Rebuilt at each session's first barrier.
__device__ bool breadth_table_matches(const double *table,int F,int known,int accepting) {
    return known>=0 && known<=F && accepting>=0 && accepting<=known && table[0]==(double)known;
}
__device__ double acceptance_breadth(const double *table,int F,int known,int accepting) {
    if(breadth_table_matches(table,F,known,accepting)) return table[1+accepting];
    return known>0 ? (double)accepting/known : 0.;
}
__device__ double acceptance_root(const double *table,int F,int known,int accepting,double breadth) {
    if(breadth_table_matches(table,F,known,accepting)) return table[F+2+accepting];
    return sqrt(breadth);
}
__device__ void prepare_acceptance_entry(double *table,int F,int known,int accepting) {
    double value=known>0 ? (double)accepting/known : 0.;
    table[1+accepting]=value; table[F+2+accepting]=sqrt(value);
}
'''


def breadth_table_source(source):
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Unexpected breadth-table source anchor')
        source = source.replace(old, new)
    edit('struct Local {', BREADTH_HELPERS+'\nstruct Local {')
    edit('    int G, F, history;', '    int G, F, history; double* breadth_table;')
    edit('observations,observation_valid,G,F,history};',
         'observations,observation_valid,G,F,history,trace+(long long)max_attempts*10};')
    edit('        double breadth=known>0 ? (double)accepting/known : 0.;',
         '        double breadth=acceptance_breadth(breadth_table,F,known,accepting);')
    if source.count('sqrt(breadth)') != 3:
        raise ValueError('Unexpected breadth-root source anchors')
    # Keep the helper fallback itself unchanged.
    source = source.replace('*sqrt(breadth)*',
                            '*acceptance_root(breadth_table,F,known,accepting,breadth)*')
    edit('if(tid==0) {control[0]=control[1]=control[2]=0;totals[0]=totals[1]=0.;}',
         'if(tid==0) {control[0]=control[1]=control[2]=0;totals[0]=totals[1]=0.;\n'
         '            int known=-1;\n'
         '            if(deal!=2 && (params[0]>EPS || params[3]>EPS)) {\n'
         '                known=0;for(int f=0;f<F;++f) known+=ids[f]>=0;\n'
         '            }\n'
         '            s.breadth_table[0]=(double)known;\n'
         '        }')
    edit('        session_barrier(grid);\n        for(int i=tid;i<cells;i+=stride) {',
         '        session_barrier(grid);\n'
         '        for(int k=tid;k<=(int)s.breadth_table[0];k+=stride)\n'
         '            prepare_acceptance_entry(s.breadth_table,F,(int)s.breadth_table[0],k);\n'
         '        for(int i=tid;i<cells;i+=stride) {')
    return source


class BreadthTableBasketPopulation(ActorGraphBasketPopulation):
    """Computational candidate only; normal GPU and native Rust stay unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        source = (Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code = specialize_session_source(breadth_table_source(source), self.goods, self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel = self.cp.RawKernel(code, 'basket_session',
                options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
                enable_cooperative_groups=True)
            slots = 2*self.friends+3
            self.session.scratch['trace'] = self.cp.empty(
                (self.session._attempt_capacity+(slots+9)//10, 10), self.cp.float64)
