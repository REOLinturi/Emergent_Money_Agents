from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_trace_probe import ThinTraceSession, ThinTraceBasketPopulation, thin_trace_source
from emergent_money.basket_gpu_session import capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session, assert_common_pair_list


def test_omitted_fields_are_not_read_by_population_replay():
    source=(Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    assert source.count('event[')==10
    code=thin_trace_source(source)
    assert code.count('event[')==7
    replay=(Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_population_kernel.cu').read_text(encoding='utf-8')
    for index in (5,8,9):
        assert f't[{index}]' not in replay
        assert f'event[{index}]' not in code
    with pytest.raises(ValueError,match='trace anchor'):
        thin_trace_source(code)


@pytest.mark.parametrize('goods,friends',[(3,8),(17,17),(24,8),(100,30),(100,100),(129,8),(257,8)])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('chunk,threads',[(1,64),(3,128),(128,256)])
def test_every_native_final_field_cache_and_counter_unchanged(cuda,native,goods,friends,deal,chunk,threads):
    engine=fixture_engine(goods=goods,friends=friends)
    normal,_=compare_session(engine,native,deal=deal,chunk=chunk,threads=threads)
    gpu=ThinTraceSession(capture_session(engine,0,native,deal_type=deal))
    gpu.scratch['trace'].fill(np.nan)
    gpu.execute(attempt_chunk=chunk,threads=threads)
    for name,expected in normal.device.items():
        np.testing.assert_array_equal(cuda.asnumpy(gpu.device[name]),cuda.asnumpy(expected),err_msg=name)
    for name,expected in normal.scratch.items():
        if name!='trace':
            np.testing.assert_array_equal(cuda.asnumpy(gpu.scratch[name]),cuda.asnumpy(expected),err_msg=name)
    count=int(cuda.asnumpy(gpu.scratch['control'])[0])
    actual_trace=cuda.asnumpy(gpu.scratch['trace'])
    np.testing.assert_array_equal(actual_trace[:count][:,[0,1,2,3,4,6,7]],
        cuda.asnumpy(normal.scratch['trace'])[:count][:,[0,1,2,3,4,6,7]])
    assert np.isnan(actual_trace[:,[5,8,9]]).all()
    assert_common_pair_list(gpu,cuda)
    with pytest.raises(RuntimeError,match='does not expose complete attempt traces'):
        gpu.run()


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_three_whole_cycles_metrics_and_subnormal_observations(cuda,native,reserve):
    engine=fixture_engine(goods=9,friends=4,reserve=reserve)
    engine.state.friend_sold[:,::2]=np.nextafter(np.float32(0),np.float32(1))
    gpu=ThinTraceBasketPopulation(engine)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)


def test_smaller_limit_reset_and_nan_failure_publication_are_unchanged(cuda,native,monkeypatch):
    engine=fixture_engine()
    gpu=ThinTraceSession(capture_session(engine,0,native,max_attempts=17))
    gpu.execute(attempt_chunk=1)
    gpu.reset(capture_session(engine,0,native,max_attempts=2))
    gpu.scratch['trace'].fill(np.nan)
    gpu.execute(attempt_chunk=1)
    normal,_=compare_session(engine,native,max_attempts=2,chunk=1)
    np.testing.assert_array_equal(cuda.asnumpy(gpu.device['local']),cuda.asnumpy(normal.device['local']))
    assert np.isnan(cuda.asnumpy(gpu.scratch['trace'])[:,[5,8,9]]).all()
    with pytest.raises(ValueError,match='capacity'):
        gpu.reset(capture_session(engine,0,native,max_attempts=18))
    owner=ThinTraceBasketPopulation(engine)
    with owner.stream:
        before=cuda.asnumpy(owner.core).copy()
    rebuild=owner.session.search._rebuild_scores
    def corrupt(device,**kwargs):
        rebuild(device,**kwargs)
        owner.session.search._invalid.fill(1)
    monkeypatch.setattr(owner.session.search,'_rebuild_scores',corrupt)
    with pytest.raises(FloatingPointError,match='NaN score'):
        owner.run_sessions([0])
    with owner.stream:
        np.testing.assert_array_equal(cuda.asnumpy(owner.core),before)
    with pytest.raises(RuntimeError,match='re-import'):
        owner.export_engine()
