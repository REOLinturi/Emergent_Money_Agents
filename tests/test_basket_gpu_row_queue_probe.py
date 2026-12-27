from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_row_queue_probe import RowQueueSession, RowQueueBasketPopulation, row_queue_source
from emergent_money.basket_gpu_session import capture_session
from test_basket_gpu_session import cuda,native,fixture_engine
import test_basket_gpu_row_publish_probe as row_gates


def test_all_rows_claimed_once_and_existing_grid_dependencies_preserved():
    source=(Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    code=row_queue_source(source)
    assert code.count('session_barrier(grid);')==source.count('session_barrier(grid);')
    assert code.count('event[')==source.count('event[')==10
    assert 'atomicAdd(row_queue,1u)' in code and 'if(need>=(unsigned int)G) break;' in code
    assert code.index('if(tid==0) *row_queue=0u;')<code.index('// The winner is the smallest')
    with pytest.raises(ValueError):
        row_queue_source(code)


@pytest.mark.parametrize('goods,friends',[(3,8),(17,17),(24,8),(100,30),(100,100),(129,8),(257,8)])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('chunk,threads',[(1,64),(3,128),(128,256)])
def test_every_attempt_field_and_cache_native_parity(cuda,native,monkeypatch,goods,friends,deal,chunk,threads):
    monkeypatch.setattr(row_gates,'RowPublishSession',RowQueueSession)
    row_gates.test_every_attempt_and_field_native_parity(cuda,native,goods,friends,deal,chunk,threads)


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_three_whole_cycles_subnormals_reports_and_reciprocal_histories(cuda,native,monkeypatch,reserve):
    monkeypatch.setattr(row_gates,'RowPublishBasketPopulation',RowQueueBasketPopulation)
    row_gates.test_three_whole_cycles_reciprocal_links_reports_and_subnormals(cuda,native,reserve)


def test_lower_reset_empty_session_and_nan_failure(cuda,native,monkeypatch):
    monkeypatch.setattr(row_gates,'RowPublishSession',RowQueueSession)
    monkeypatch.setattr(row_gates,'RowPublishBasketPopulation',RowQueueBasketPopulation)
    row_gates.test_smaller_limit_reset_empty_session_and_failed_publication(cuda,native,monkeypatch)
    engine=fixture_engine()
    gpu=RowQueueSession(capture_session(engine,0,native,max_attempts=17))
    gpu.row_queue.fill(0xffffffff)
    gpu.run(attempt_chunk=1)
    gpu.reset(capture_session(engine,0,native,max_attempts=2))
    gpu.row_queue.fill(0xffffffff)
    gpu.run(attempt_chunk=1)
    assert int(cuda.asnumpy(gpu.row_queue)[0])==0
    assert gpu.row_queue.data.ptr==gpu.scratch['trace'].data.ptr+17*80
    with pytest.raises(ValueError,match='capacity'):
        gpu.reset(capture_session(engine,0,native,max_attempts=18))
