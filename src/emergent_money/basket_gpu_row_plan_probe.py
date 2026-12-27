"""Speculative row-local arithmetic, never parallel binding agent decisions."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import specialize_session_source


def row_plan_source(source, *, full_trade=False):
    if not isinstance(full_trade,bool):
        raise ValueError('full_trade must be bool')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f'Unexpected row-plan source anchor: {old!r}')
        source=source.replace(old,new)

    begin='                    double incoming=quotes[peer+3*G+need], outgoing=quotes[peer+4*G+offer];'
    end='                    double* event=trace+(long long)control[0]*10;'
    if source.count(begin)!=1 or source.count(end)!=1:
        raise ValueError('Unexpected row-plan quantity anchors')
    calculation=source[source.index(begin):source.index(end)]
    price_calculation=''
    if full_trade:
        price_begin='                        double out=quantity*ratio/fmax(outgoing,EPS), peer_out=quantity/fmax(incoming,EPS), peer_in=quantity*ratio;'
        price_end='                        commit={1,need,offer,f,row,'
        if source.count(price_begin)!=1 or source.count(price_end)!=1:
            raise ValueError('Unexpected row-plan price anchors')
        price_calculation=source[source.index(price_begin):source.index(price_end)]
        edit(price_calculation,'''                        const double out=plan.out,peer_out=plan.peer_out,peer_in=plan.peer_in;
                        const float own_before=plan.own_before,peer_need_before=plan.peer_need_before,peer_offer_before=plan.peer_offer_before;
                        const double mp=plan.mp,ms=plan.ms,fp=plan.fp,fs=plan.fs;
''')
        edit('(int)(cm>1. && cf>1.),','plan.gains,')
    helper='''struct RowPlan {
    double maximum,quantity,ratio,incoming,outgoing;
    int reason; unsigned char budget;
''' + ('''    double out,peer_out,peer_in,mp,ms,fp,fs;
    float own_before,peer_need_before,peer_offer_before; int gains;
''' if full_trade else '') + '''};
static_assert(sizeof(RowPlan)<=192,"RowPlan scratch reservation too small");

__device__ RowPlan plan_row(Local s,const float* quotes,Key key,int need,int deal,
                          unsigned char* scratch_budget) {
    RowPlan plan={};
    if(key==INVALID_KEY) return plan;
    const int G=s.G,local=(unsigned int)key,f=local/G,offer=local%G,row=f+1;
    const int peer=(3+5*f)*G;
    const int* roles=s.roles;
    const double* params=s.params;
    // Speculative target computation writes only private scratch. In particular,
    // nonwinning rows must not change the authoritative budget/cache flags.
    scratch_budget[need]=s.budget_sensitive[need];
    s.budget_sensitive=scratch_budget;
    const double maximum=s.target_valid[need]?s.targets[need]:s.compute_maximum_need(need,deal);
    plan.maximum=maximum;plan.budget=scratch_budget[need];
    if(maximum<=0.) return plan;
''' + calculation + ('''
    if(!reason) {
''' + price_calculation + '''
        plan.out=out;plan.peer_out=peer_out;plan.peer_in=peer_in;
        plan.mp=mp;plan.ms=ms;plan.fp=fp;plan.fs=fs;plan.gains=(int)(cm>1. && cf>1.);
        plan.own_before=own_before;plan.peer_need_before=peer_need_before;plan.peer_offer_before=peer_offer_before;
    }
''' if full_trade else '') + '''
    plan.quantity=quantity;plan.ratio=ratio;plan.incoming=incoming;plan.outgoing=outgoing;plan.reason=reason;
    return plan;
}

'''
    edit(calculation,'''                    const RowPlan plan=plans[need];
                    const double incoming=plan.incoming,outgoing=plan.outgoing;
                    const double ratio=plan.ratio,quantity=plan.quantity;
                    const int reason=plan.reason;
''')
    edit('struct TradeCommit {',helper+'struct TradeCommit {')
    edit('    const int cells=F*G;','''    RowPlan* plans=(RowPlan*)(trace+(long long)max_attempts*10);
    unsigned char* planned_budgets=(unsigned char*)(plans+G);
    const int cells=F*G;''')
    edit('''        session_barrier(grid);
        // The winner is the smallest score key,''','''        // State/quotes stay frozen until every speculative row has finished.
        // All canonical minima are still computed, including nonwinning rows.
        for(int need=blockIdx.x;need<G;need+=gridDim.x) if(threadIdx.x==0)
            plans[need]=plan_row(s,quotes,best[need],need,deal,planned_budgets);
        session_barrier(grid);
        // The winner is the smallest score key,''')
    edit('                double maximum=s.maximum_need(need,deal);','''                const double maximum=plans[need].maximum;
                if(!target_valid[need]) {
                    targets[need]=maximum;target_valid[need]=1;
                    budget_sensitive[need]=plans[need].budget;
                }''')
    return source


def install_row_plan(session, *, full_trade=False):
    if session.rank_mode!='unsorted' or session.warp_rows:
        raise ValueError('Row-plan probe requires the ordinary unsorted block-row schedule')
    path=Path(__file__).parent/'backend/basket_session_kernel.cu'
    code=specialize_session_source(row_plan_source(path.read_text(encoding='utf-8'),full_trade=full_trade),session.goods,session.friends)
    cp=session.cp
    session.kernel=cp.RawKernel(code,'basket_session',
        options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),enable_cooperative_groups=True)
    session.source_hash=hashlib.sha256(code.encode()).hexdigest()
    # Bound ABI padding with a compile-time assertion, including full-trade
    # speculative price/commit arithmetic. The budget array has separate bytes.
    tail_bytes=193*session.goods
    extra=(tail_bytes+79)//80
    session.scratch['trace']=cp.empty((session._attempt_capacity+extra,10),cp.float64)
    session.row_plan_tail_bytes=extra*80


class RowPlanBasketPopulation(ResidentBasketPopulation):
    """Explicit computational probe, unchanged winning decision/publication."""

    def __init__(self,engine,*,full_trade=False,**kwargs):
        super().__init__(engine,**kwargs)
        install_row_plan(self.session,full_trade=full_trade)
        self.stats['row_plan_tail_bytes']=self.session.row_plan_tail_bytes
        self.stats['row_plan_full_trade']=full_trade
