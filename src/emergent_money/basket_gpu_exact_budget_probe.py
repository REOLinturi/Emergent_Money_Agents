"""Isolated, guarded exact memoization of the actor's source budget.

For nonnegative f32 sources spanning at most 53-24-ceil(log2(G)) exponents,
EVERY partial sum and a nonnegative source delta are exactly representable in
f64. Otherwise targets use the original ascending sum. No reassociation of
rounded sums is accepted, and no economic quantity/price/target rule changes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from .basket_gpu_session import specialize_session_source


BUDGET_HELPERS = r'''
// cache: sum, enabled, lowest source exponent (999 if empty), span, G sources.
__device__ int source_exponent(double value) {
    // Every nonzero widened f32 is a NORMAL f64, even an f32 subnormal.
    return (int)(((unsigned long long)__double_as_longlong(value)>>52)&2047u)-1023;
}
__device__ void initialize_source_budget(double *cache,int G) {
    int bits=0; for(int n=G-1;n>0;n>>=1) ++bits;
    int minimum=999,maximum=-999;
    double total=0.; bool enabled=bits<=29;
    for(int g=0;g<G;++g) {
        double value=cache[4+g]; total+=value;
        if(!isfinite(value) || value<0.) enabled=false;
        else if(value>0.) {
            int e=source_exponent(value); minimum=min(minimum,e); maximum=max(maximum,e);
        }
    }
    cache[0]=total; cache[1]=enabled && (minimum==999 || maximum-minimum<=29-bits);
    cache[2]=minimum; cache[3]=29-bits;
}
__device__ void update_source_budget(double *cache,int G,int good,double next) {
    if(!cache[1]) return;
    double before=cache[4+good];
    if(!isfinite(next) || next<before || next<0.) {cache[1]=0.; return;}
    int minimum=(int)cache[2];
    if(next>0.) {
        int e=source_exponent(next);
        if(minimum==999) {minimum=e;cache[2]=e;}
        if(e<minimum || e-minimum>(int)cache[3]) {cache[1]=0.; return;}
    }
    cache[0]+=next-before; cache[4+good]=next;
}
'''


def exact_budget_source(source):
    def edit(old,new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Unexpected exact-budget source anchor')
        source = source.replace(old,new)
    edit('struct Local {',BUDGET_HELPERS+'\nstruct Local {')
    edit('    int G, F, history;', '    int G, F, history; double* source_budget;')
    edit('                double budget=0.;\n                for(int g=0;g<G;++g) budget+=source(g,false);',
        '                double budget=0.;\n                if(source_budget[1]) budget=source_budget[0];\n'
        '                else for(int g=0;g<G;++g) budget+=source(g,false);')
    edit('observations,observation_valid,G,F,history};',
        'observations,observation_valid,G,F,history,trace+(long long)max_attempts*10};')
    edit('if(tid==0) {control[0]=control[1]=control[2]=0;totals[0]=totals[1]=0.;}',
        'if(tid==0) {control[0]=control[1]=control[2]=0;totals[0]=totals[1]=0.;\n'
        '            s.source_budget[1]=0.;\n'
        '            if(params[3]>EPS) {\n'
        '                for(int g=0;g<G;++g) s.source_budget[4+g]=s.source(g,false);\n'
        '                initialize_source_budget(s.source_budget,G);\n'
        '            }\n        }')
    edit('                invalidate_after_trade(s,commit,deal,pairwise,raw_keys,forbidden,dirty,',
        '                if(threadIdx.x==0 && s.source_budget[1]) update_source_budget(s.source_budget,G,commit.need,s.source(commit.need,false));\n'
        '                invalidate_after_trade(s,commit,deal,pairwise,raw_keys,forbidden,dirty,')
    return source


class ExactBudgetBasketPopulation(ActorGraphBasketPopulation):
    """Computational candidate only. Neither Rust nor normal GPU is modified."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        source = (Path(__file__).parent/'backend/basket_session_kernel.cu').read_text(encoding='utf-8')
        code = specialize_session_source(exact_budget_source(source),self.goods,self.friends)
        self.experimental_session_sha256 = hashlib.sha256(code.encode()).hexdigest()
        with self.stream:
            self.session.kernel = self.cp.RawKernel(code,'basket_session',
                options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
                enable_cooperative_groups=True)
            self.session.scratch['trace'] = self.cp.empty(
                (self.session._attempt_capacity+(self.goods+13)//10,10),self.cp.float64)
