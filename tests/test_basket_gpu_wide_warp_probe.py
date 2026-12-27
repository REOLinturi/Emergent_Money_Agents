import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_wide_warp_probe import (
    WideWarpSession, WideWarpBasketPopulation, WideLaunch, parallel_warp_observation_source)
from emergent_money.basket_gpu_warp_probe import compact_warp_source
from emergent_money.basket_gpu_session import capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session, assert_common_pair_list


def test_parallel_composition_keeps_ordered_sums_and_rejects_repeated_source():
    from pathlib import Path
    source=(Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    code=parallel_warp_observation_source(compact_warp_source(source))
    assert 'for(int f=lane;f<F;f+=32)' in code
    assert 'for(int f=0;f<F;++f) if(ids[f]>=0)' in code
    with pytest.raises(ValueError,match='anchor'):
        parallel_warp_observation_source(code)


@pytest.mark.parametrize('goods,friends',[(3,8),(17,17),(24,8),(100,30),(100,100),(129,8),(257,8)])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('blocks,width,chunk',[(1,512,1),(2,1024,3),(4,1024,128)])
@pytest.mark.parametrize('parallel',[False,True])
def test_all_attempts_live_commits_partial_rows_and_wide_reductions(cuda,native,goods,friends,deal,blocks,width,chunk,parallel):
    engine=fixture_engine(goods=goods,friends=friends)
    gpu=WideWarpSession(capture_session(engine,0,native,deal_type=deal),blocks=blocks,wide_threads=width,parallel_observations=parallel)
    compare_session(engine,native,reused=gpu,deal=deal,chunk=chunk)
    assert_common_pair_list(gpu,cuda)
    assert gpu.stats['actual_threads']==width
    assert gpu.wide_grid_limit>=blocks


@pytest.mark.parametrize('blocks,width',[(1,512),(1,1024),(4,1024)])
@pytest.mark.parametrize('parallel',[False,True])
def test_equal_scores_dense_refill_empty_and_lower_attempt_reset(cuda,native,blocks,width,parallel):
    engine=fixture_engine(goods=17,friends=8)
    s=engine.state
    s.role[:]=11;s.needs_level[:]=1;s.purchase_price[:]=2;s.purchase_price[0]=1;s.sales_price[:]=1
    s.transparency[:]=1;s.stock[:]=3*s.base_need;s.stock_limit[:]=10*s.base_need
    gpu=WideWarpSession(capture_session(engine,0,native,max_attempts=71),blocks=blocks,wide_threads=width,parallel_observations=parallel)
    compare_session(engine,native,reused=gpu,max_attempts=71,chunk=1)
    assert_common_pair_list(gpu,cuda)
    compare_session(engine,native,reused=gpu,max_attempts=2,deal=2,chunk=1)
    assert_common_pair_list(gpu,cuda)
    s.friend_id[0]=-1
    compare_session(engine,native,reused=gpu,max_attempts=71)
    assert_common_pair_list(gpu,cuda)


@pytest.mark.parametrize('width',[512,1024])
@pytest.mark.parametrize('reserve',[0.,.5,2.])
@pytest.mark.parametrize('parallel',[False,True])
def test_three_whole_cycles_and_subnormal_observation_order(cuda,native,width,reserve,parallel):
    engine=fixture_engine(goods=9,friends=4,reserve=reserve)
    engine.state.friend_sold[:,::2]=np.nextafter(np.float32(0),np.float32(1))
    gpu=WideWarpBasketPopulation(engine,wide_threads=width,blocks=2,parallel_observations=parallel)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)


@pytest.mark.parametrize('width',[0,256,True,512.,1024.5])
def test_bad_width_fails_before_import(cuda,native,width):
    with pytest.raises(ValueError,match='512 or 1024'):
        WideWarpBasketPopulation(fixture_engine(),wide_threads=width)


def test_actual_occupancy_and_launch_geometry_are_checked(cuda,native):
    gpu=WideWarpSession(capture_session(fixture_engine(),0,native),blocks=1)
    with pytest.raises(ValueError,match='occupancy'):
        WideLaunch(cuda,gpu.kernel.kernel,1024,gpu.wide_grid_limit+1)
    with pytest.raises(ValueError,match='validated grid'):
        gpu.kernel((1,),(512,),())
    with pytest.raises(ValueError,match='logical 256'):
        gpu.execute(threads=512)
    assert gpu.kernel.attributes['max_threads_per_block']>=1024


def test_nan_guard_still_precedes_any_population_publication(cuda,native,monkeypatch):
    gpu=WideWarpBasketPopulation(fixture_engine())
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
