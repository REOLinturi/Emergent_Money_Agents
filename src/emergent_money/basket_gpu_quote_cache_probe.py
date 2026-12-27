"""Exact last-key memoization of immutable session ratios/final price quotes."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .basket_gpu_population import ResidentBasketPopulation
from .basket_gpu_session import specialize_session_source

ACCOUNTING_SHA256='187f3acf8517c3f31311162d6b317cdb7768755a3ee53ddbfc3b2ff1b81566cc'


def quote_cache_source(source):
    source=source.replace('\r\n','\n')
    # The proof requires no BUY/SELL mutation in binding accounting. Refuse a
    # future changed accounting body until that invariance is reviewed again.
    accounting=source.split('__device__ void commit_accounting(',1)[1].split(
        '__device__ void invalidate_after_trade(',1)[0]
    if hashlib.sha256(accounting.encode()).hexdigest()!=ACCOUNTING_SHA256:
        raise ValueError('Frozen quotes require the verified nonmutating price accounting body')
    def edit(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise ValueError(f'Unexpected frozen-quote source anchor: {old!r}')
        source=source.replace(old,new)
    ratio_start='                    double ratio=((double)s.at(SELL,row,need)/'
    ratio_end='                    double quantity='
    if source.count(ratio_start)!=1 or source.count(ratio_end)!=1:
        raise ValueError('Unexpected frozen-quote ratio anchors')
    ratio=source[source.index(ratio_start):source.index(ratio_end)]
    edit(ratio,'''                    FrozenQuoteCache& quote=quote_cache[need];
                    if(quote.ratio_key!=key) {
''' + ratio.replace('double ratio=','quote.ratio=') + '''
                        quote.ratio_key=key;
                    }
                    const double ratio=quote.ratio;
''')
    price_start='                        double me=(double)__fdiv_rn('
    price_end='                        commit={1,need,offer,f,row,'
    if source.count(price_start)!=1 or source.count(price_end)!=1:
        raise ValueError('Unexpected frozen-quote price anchors')
    prices=source[source.index(price_start):source.index(price_end)]
    edit('(int)(cm>1. && cf>1.),','quote.gains,')
    edit(prices,'''                        if(quote.price_key!=key) {
''' + prices + '''
                            quote.mp=(float)mp;quote.ms=(float)ms;quote.fp=(float)fp;quote.fs=(float)fs;
                            quote.gains=(int)(cm>1. && cf>1.);quote.price_key=key;
                        }
                        const double mp=(double)quote.mp,ms=(double)quote.ms,fp=(double)quote.fp,fs=(double)quote.fs;
''')
    edit('struct TradeCommit {','''struct FrozenQuoteCache {
    Key ratio_key,price_key;double ratio;float mp,ms,fp,fs;int gains;
};
static_assert(sizeof(FrozenQuoteCache)<=64,"FrozenQuoteCache scratch reservation too small");

struct TradeCommit {''')
    edit('    const int cells=F*G;','''    FrozenQuoteCache* quote_cache=(FrozenQuoteCache*)(trace+(long long)max_attempts*10);
    const int cells=F*G;''')
    edit('            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;',
        '''            target_valid[g]=budget_sensitive[g]=observation_valid[g]=0;
            quote_cache[g].ratio_key=quote_cache[g].price_key=INVALID_KEY;''')
    return source


def install_quote_cache(session):
    path=Path(__file__).parent/'backend/basket_session_kernel.cu'
    code=specialize_session_source(quote_cache_source(path.read_text(encoding='utf-8')),session.goods,session.friends)
    cp=session.cp
    session.kernel=cp.RawKernel(code,'basket_session',options=(
        '--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),enable_cooperative_groups=True)
    session.source_hash=hashlib.sha256(code.encode()).hexdigest()
    extra=(64*session.goods+79)//80
    session.scratch['trace']=cp.empty((session._attempt_capacity+extra,10),cp.float64)
    session.quote_cache_bytes=extra*80


class FrozenQuoteBasketPopulation(ResidentBasketPopulation):
    """Explicit diagnostic memoization, not new information or trade heuristics."""

    def __init__(self,engine,**kwargs):
        super().__init__(engine,**kwargs)
        install_quote_cache(self.session)
        self.stats['frozen_quote_cache_bytes']=self.session.quote_cache_bytes
