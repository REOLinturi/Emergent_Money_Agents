import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_control_probe import PinnedControlSession, PinnedControlBasketPopulation
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session


@pytest.mark.parametrize('seed',[19,41,2009])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('chunk',[1,128])
def test_pinned_control_trace_and_every_commit_match_native(cuda,native,seed,deal,chunk):
    engine=fixture_engine(seed)
    capture=capture_session(engine,0,native,deal_type=deal)
    gpu=PinnedControlSession(capture)
    compare_session(engine,native,deal=deal,reused=gpu,chunk=chunk)


def test_control_return_is_owned_and_reset_does_not_alias(cuda,native):
    engine=fixture_engine()
    capture=capture_session(engine,0,native)
    gpu=PinnedControlSession(capture)
    first=gpu.execute(attempt_chunk=1)
    saved=first.copy()
    assert not np.shares_memory(first,gpu._host_control)
    gpu._host_control.fill(-77)
    np.testing.assert_array_equal(first,saved)
    gpu.reset(capture_session(engine,1,native,deal_type=2))
    actual=gpu.execute(attempt_chunk=1)
    oracle=ResidentBasketSession(capture_session(engine,1,native,deal_type=2)).execute(attempt_chunk=1)
    np.testing.assert_array_equal(actual,oracle)
    np.testing.assert_array_equal(first,saved)
    assert gpu.stats['returned_bytes']==20*gpu.stats['host_launches']


def test_pinned_control_uses_current_private_stream(cuda,native):
    engine=fixture_engine()
    capture=capture_session(engine,0,native)
    gpu=PinnedControlSession(capture)
    cuda.cuda.get_current_stream().synchronize()
    with cuda.cuda.Stream(non_blocking=True):
        compare_session(engine,native,reused=gpu,chunk=1)


def test_score_error_invalidates_before_result_is_returned(cuda,native):
    gpu=PinnedControlSession(capture_session(fixture_engine(),0,native))
    gpu.scratch['control'][4]=1
    # Existing error flag is authoritative even if its score validation was
    # performed earlier. Transport must not convert it into successful output.
    with pytest.raises(FloatingPointError):
        gpu.execute(attempt_chunk=1)
    with pytest.raises(RuntimeError,match='reset'):
        gpu.execute()


def test_complete_three_cycles_preserve_state_reports_and_history(cuda,native):
    engine=fixture_engine(goods=9,friends=4)
    gpu=PinnedControlBasketPopulation(engine)
    assert gpu.stats['pinned_control_bytes']==20
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(engine,actual)['mismatches']
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
