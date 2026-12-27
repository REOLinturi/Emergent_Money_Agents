from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_row_plan_probe import RowPlanBasketPopulation, install_row_plan, row_plan_source
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session


@pytest.mark.parametrize('full',[False,True])
def test_composition_keeps_original_quantity_operations_and_is_not_repeatable(full):
    path=Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu'
    code=row_plan_source(path.read_text(encoding='utf-8'),full_trade=full)
    assert 's.budget_sensitive=scratch_budget;' in code
    assert 'budget_sensitive[need]=plans[need].budget;' in code
    assert 'quantity=fmin(quantity,cap/fmax(ratio,EPS));' in code
    with pytest.raises(ValueError,match='anchor'):
        row_plan_source(code)


@pytest.mark.parametrize('goods,friends',[(3,8),(24,8),(100,30),(100,100),(129,8)])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('chunk',[1,128])
@pytest.mark.parametrize('full',[False,True])
def test_every_attempt_and_commit_matches_native(cuda,native,goods,friends,deal,chunk,full):
    engine=fixture_engine(goods=goods,friends=friends)
    capture=capture_session(engine,0,native,deal_type=deal)
    gpu=ResidentBasketSession(capture)
    install_row_plan(gpu,full_trade=full)
    compare_session(engine,native,reused=gpu,deal=deal,max_attempts=capture['max_attempts'],chunk=chunk)


@pytest.mark.parametrize('reserve',[0.,.5,2.])
@pytest.mark.parametrize('full',[False,True])
def test_three_cycles_keep_budget_caches_private_until_winning(cuda,native,reserve,full):
    engine=fixture_engine(goods=9,friends=4)
    engine.config.experimental_exchange_media_reserve_bias=reserve
    s=engine.state
    s.friend_sold[:]=np.nextafter(np.float32(0),np.float32(1))
    s.friend_sold[:,::2]=1000
    gpu=RowPlanBasketPopulation(engine,full_trade=full)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(engine,actual)['mismatches']
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)


@pytest.mark.parametrize('mode', ['sorted','warp'])
def test_unsupported_diagnostic_layout_is_rejected(cuda,native,mode):
    gpu=ResidentBasketSession(capture_session(fixture_engine(),0,native),
        rank_mode='sorted' if mode=='sorted' else 'unsorted',warp_rows=mode=='warp')
    with pytest.raises(ValueError,match='block-row'):
        install_row_plan(gpu)


def test_diagnostic_tail_does_not_allow_attempt_capacity_to_grow(cuda,native):
    engine=fixture_engine()
    gpu=ResidentBasketSession(capture_session(engine,0,native,max_attempts=17))
    install_row_plan(gpu)
    with pytest.raises(ValueError,match='attempt capacity'):
        gpu.reset(capture_session(engine,0,native,max_attempts=18))
