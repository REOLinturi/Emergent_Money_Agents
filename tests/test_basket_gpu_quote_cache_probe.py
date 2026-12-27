from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_quote_cache_probe import FrozenQuoteBasketPopulation, install_quote_cache, quote_cache_source
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session


def test_cache_refuses_changed_price_accounting_and_repeated_composition():
    path=Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu'
    source=path.read_text(encoding='utf-8')
    code=quote_cache_source(source)
    assert 'quote.gains,' in code and 'quote.ratio_key!=key' in code
    with pytest.raises(ValueError,match='accounting'):
        quote_cache_source(source.replace('case 0: destination=&s.at(deal==1?STOCK:NEED,','case 0: destination=&s.at(deal==1?BUY:NEED,'))
    with pytest.raises(ValueError,match='anchor'):
        quote_cache_source(code)


@pytest.mark.parametrize('goods,friends',[(3,8),(24,8),(100,30),(100,100),(129,8)])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('chunk',[1,128])
def test_cached_quotes_preserve_every_attempt_and_commit(cuda,native,goods,friends,deal,chunk):
    engine=fixture_engine(goods=goods,friends=friends)
    capture=capture_session(engine,0,native,deal_type=deal)
    gpu=ResidentBasketSession(capture)
    install_quote_cache(gpu)
    compare_session(engine,native,reused=gpu,deal=deal,max_attempts=capture['max_attempts'],chunk=chunk)


@pytest.mark.parametrize('rank,warp',[('unsorted',False),('unsorted',True),('sorted',False)])
def test_reset_with_changed_prices_does_not_reuse_another_sessions_quotes(cuda,native,rank,warp):
    engine=fixture_engine()
    gpu=ResidentBasketSession(capture_session(engine,0,native),rank_mode=rank,warp_rows=warp)
    install_quote_cache(gpu)
    compare_session(engine,native,reused=gpu,chunk=1)
    engine.state.purchase_price*=np.float32(1.37)
    engine.state.sales_price*=np.float32(.79)
    compare_session(engine,native,reused=gpu,chunk=1)


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_complete_three_cycles_are_exact_with_subnormal_memories(cuda,native,reserve):
    engine=fixture_engine(goods=9,friends=4,reserve=reserve)
    engine.state.friend_sold[:,::2]=np.nextafter(np.float32(0),np.float32(1))
    gpu=FrozenQuoteBasketPopulation(engine)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)


@pytest.mark.parametrize('scale',[1e-30,1e-6,1e15])
def test_extreme_finite_quote_scales_match_original_operations(cuda,native,scale):
    engine=fixture_engine(goods=9,friends=8)
    engine.state.purchase_price*=np.float32(scale)
    engine.state.sales_price*=np.float32(scale)
    gpu=ResidentBasketSession(capture_session(engine,0,native))
    install_quote_cache(gpu)
    compare_session(engine,native,reused=gpu,chunk=1)


def test_score_failure_precedes_cache_use_and_engine_publication(cuda,native,monkeypatch):
    gpu=FrozenQuoteBasketPopulation(fixture_engine())
    with gpu.stream:
        before=cuda.asnumpy(gpu.core).copy()
    rebuild=gpu.session.search._rebuild_scores
    def corrupt(device,**kwargs):
        rebuild(device,**kwargs)
        gpu.session.search._invalid.fill(1)
    monkeypatch.setattr(gpu.session.search,'_rebuild_scores',corrupt)
    with pytest.raises(FloatingPointError,match='NaN score'):
        gpu.run_sessions([0])
    with gpu.stream:
        np.testing.assert_array_equal(cuda.asnumpy(gpu.core),before)
    with pytest.raises(RuntimeError,match='re-import'):
        gpu.export_engine()
