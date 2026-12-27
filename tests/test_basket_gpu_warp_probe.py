from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_warp_probe import CompactWarpBasketPopulation, compact_warp_source
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session, specialize_session_source
from emergent_money.agent_wave_probe import compare_states, COUNTERS
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session


def source():
    return (Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')


def test_compact_warp_composition_keeps_full_canonical_choice_and_exact_observations():
    code=compact_warp_source(source())
    assert 'for(int index=lane;index<(int)common[0];index+=32)' in code
    assert 'chosen=warp_minimum(chosen);' in code
    assert 'observation_valid[good]=1;' in code
    assert 'f<F;++f' in code
    with pytest.raises(ValueError,match='anchor'):
        compact_warp_source(code)


@pytest.mark.parametrize('goods,friends',[(3,8),(24,8),(100,30),(100,100),(129,8)])
@pytest.mark.parametrize('blocks,threads',[(1,64),(4,128),(8,256)])
@pytest.mark.parametrize('deal',[1,2])
def test_compact_warps_match_every_native_attempt(cuda,native,goods,friends,blocks,threads,deal):
    engine=fixture_engine(goods=goods,friends=friends)
    capture=capture_session(engine,0,native,deal_type=deal)
    gpu=ResidentBasketSession(capture,blocks=blocks,warp_rows=True)
    code=specialize_session_source(compact_warp_source(source()),goods,friends)
    gpu.kernel=cuda.RawKernel(code,'basket_session',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
        enable_cooperative_groups=True)
    compare_session(engine,native,deal=deal,reused=gpu,max_attempts=capture['max_attempts'],chunk=1,threads=threads)


@pytest.mark.parametrize('blocks',[1,4,8])
def test_all_phases_and_three_small_cycles_exact(cuda,native,blocks):
    engine=fixture_engine(goods=9,friends=4)
    tiny=np.nextafter(np.float32(0),np.float32(1))
    engine.state.friend_sold[:,::2]=tiny
    gpu=CompactWarpBasketPopulation(engine,blocks=blocks)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(engine,actual)['mismatches']
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)


@pytest.mark.parametrize('blocks',[1,4,8])
def test_equal_keys_preserve_need_slot_offer_tie_order(cuda,native,blocks):
    engine=fixture_engine(goods=7,friends=8)
    s=engine.state
    s.role[:]=11;s.needs_level[:]=1
    s.purchase_price[:]=2;s.purchase_price[0]=1;s.sales_price[:]=1
    s.transparency[:]=1;s.stock[:]=3*s.base_need;s.stock_limit[:]=10*s.base_need
    capture=capture_session(engine,0,native,max_attempts=71)
    gpu=ResidentBasketSession(capture,blocks=blocks,warp_rows=True)
    code=specialize_session_source(compact_warp_source(source()),7,8)
    gpu.kernel=cuda.RawKernel(code,'basket_session',options=('--std=c++17','--fmad=false','--ftz=false','--prec-div=true'),
        enable_cooperative_groups=True)
    compare_session(engine,native,reused=gpu,max_attempts=71,chunk=1)
