import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_occupancy_probe import OccupancyGridSession, OccupancyGridBasketPopulation
from emergent_money.basket_gpu_session import capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session


@pytest.mark.parametrize('goods,friends',[(100,30),(100,100),(129,8)])
@pytest.mark.parametrize('threads',[64,128,256])
@pytest.mark.parametrize('deal',[1,2])
def test_resident_more_than_one_block_per_sm_keeps_every_native_attempt(cuda,native,goods,friends,threads,deal):
    engine=fixture_engine(goods=goods,friends=friends)
    capture=capture_session(engine,0,native,deal_type=deal)
    gpu=OccupancyGridSession(capture)
    assert gpu.blocks==goods and gpu.blocks<=gpu._occupancy_limits[threads]
    compare_session(engine,native,reused=gpu,deal=deal,chunk=1,threads=threads)


def test_oversubscribed_grid_is_rejected_before_any_launch(cuda,native):
    capture=capture_session(fixture_engine(),0,native)
    gpu=OccupancyGridSession(capture)
    gpu.blocks=gpu._occupancy_limits[256]+1
    with pytest.raises(ValueError,match='occupancy'):
        gpu.execute()
    assert gpu.stats['host_launches']==0


def test_three_complete_cycles_preserve_reports_and_all_state(cuda,native):
    engine=fixture_engine(goods=9,friends=4)
    gpu=OccupancyGridBasketPopulation(engine)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
