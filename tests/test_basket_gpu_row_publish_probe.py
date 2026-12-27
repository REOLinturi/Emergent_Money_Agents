from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_row_publish_probe import RowPublishSession, RowPublishBasketPopulation, row_publish_source
from emergent_money.basket_gpu_session import capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session, assert_common_pair_list


def test_only_final_row_reduction_and_leader_publication_folded():
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    code = row_publish_source(source)
    assert code.count('session_barrier(grid);') == source.count('session_barrier(grid);')
    assert code.count('event[') == source.count('event[') == 10
    assert code.count('chosen=row_minimum(chosen,reductions);') == 0
    assert code.count('row_minimum(candidate,reductions);') == 1
    with pytest.raises(ValueError):
        row_publish_source(code)


@pytest.mark.parametrize('goods,friends', [(3,8),(17,17),(24,8),(100,30),(100,100),(129,8),(257,8)])
@pytest.mark.parametrize('deal', [1,2])
@pytest.mark.parametrize('chunk,threads', [(1,64),(3,128),(128,256)])
def test_every_attempt_and_field_native_parity(cuda,native,goods,friends,deal,chunk,threads):
    engine=fixture_engine(goods=goods,friends=friends)
    normal,_=compare_session(engine,native,deal=deal,chunk=chunk,threads=threads)
    gpu=RowPublishSession(capture_session(engine,0,native,deal_type=deal))
    result=gpu.run(attempt_chunk=chunk,threads=threads)
    for name,expected in normal.device.items():
        np.testing.assert_array_equal(cuda.asnumpy(gpu.device[name]),cuda.asnumpy(expected),err_msg=name)
    for name,expected in normal.scratch.items():
        if name!='trace':
            np.testing.assert_array_equal(cuda.asnumpy(gpu.scratch[name]),cuda.asnumpy(expected),err_msg=name)
    np.testing.assert_array_equal(result['trace'],cuda.asnumpy(normal.scratch['trace'])[:result['control'][0]])
    assert_common_pair_list(gpu,cuda)


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_three_whole_cycles_reciprocal_links_reports_and_subnormals(cuda,native,reserve):
    engine=fixture_engine(goods=9,friends=4,reserve=reserve)
    engine.state.friend_sold[:,::2]=np.nextafter(np.float32(0),np.float32(1))
    gpu=RowPublishBasketPopulation(engine)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)


def test_smaller_limit_reset_empty_session_and_failed_publication(cuda,native,monkeypatch):
    engine=fixture_engine()
    gpu=RowPublishSession(capture_session(engine,0,native,max_attempts=17),blocks=1)
    gpu.run(attempt_chunk=1)
    gpu.reset(capture_session(engine,0,native,max_attempts=2))
    result=gpu.run(attempt_chunk=1)
    normal,_=compare_session(engine,native,max_attempts=2,chunk=1)
    np.testing.assert_array_equal(result['trace'],cuda.asnumpy(normal.scratch['trace'])[:result['control'][0]])
    engine.state.stock.fill(0)
    gpu.reset(capture_session(engine,0,native,max_attempts=2))
    assert gpu.run(attempt_chunk=1)['control'][0]==0
    owner=RowPublishBasketPopulation(engine)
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
