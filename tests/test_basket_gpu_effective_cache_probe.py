from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_effective_cache_probe import (EffectiveCacheSession,
    EffectiveCacheBasketPopulation, effective_cache_source)
from emergent_money.basket_gpu_session import capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session, assert_common_pair_list


def test_only_invariant_effective_arithmetic_cached_with_existing_barrier():
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    code = effective_cache_source(source)
    assert code.count('session_barrier(grid);') == source.count('session_barrier(grid);')
    assert code.count('event[') == source.count('event[') == 10
    assert code.index('frozen_effective[i]=') < code.index('session_barrier(grid);',code.index('if(!control[3])'))
    with pytest.raises(ValueError):
        effective_cache_source(code)


@pytest.mark.parametrize('goods,friends', [(3,8),(17,17),(24,8),(100,30),(100,100),(129,8),(257,8)])
@pytest.mark.parametrize('deal', [1,2])
@pytest.mark.parametrize('chunk,threads', [(1,64),(3,128),(128,256)])
def test_every_attempt_trace_cache_and_native_field_unchanged(cuda,native,goods,friends,deal,chunk,threads):
    engine = fixture_engine(goods=goods,friends=friends)
    normal,_ = compare_session(engine,native,deal=deal,chunk=chunk,threads=threads)
    capture = capture_session(engine,0,native,deal_type=deal)
    gpu = EffectiveCacheSession(capture)
    gpu.frozen_effective.fill(np.nan)
    result = gpu.run(attempt_chunk=chunk,threads=threads)
    for name, expected in normal.device.items():
        np.testing.assert_array_equal(cuda.asnumpy(gpu.device[name]),cuda.asnumpy(expected),err_msg=name)
    for name, expected in normal.scratch.items():
        if name != 'trace':
            np.testing.assert_array_equal(cuda.asnumpy(gpu.scratch[name]),cuda.asnumpy(expected),err_msg=name)
    np.testing.assert_array_equal(result['trace'],cuda.asnumpy(normal.scratch['trace'])[:result['control'][0]])
    a=capture['arrays']
    base=a['local'][2]
    np.testing.assert_array_equal(cuda.asnumpy(gpu.frozen_effective),
        base+np.maximum(a['levels'][:,None]-np.float32(1),np.float32(0))*a['elastic'])
    assert_common_pair_list(gpu,cuda)


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_three_whole_cycles_changing_levels_elastic_and_subnormals(cuda,native,reserve):
    engine=fixture_engine(goods=9,friends=4,reserve=reserve)
    engine.state.friend_sold[:,::2]=np.nextafter(np.float32(0),np.float32(1))
    gpu=EffectiveCacheBasketPopulation(engine)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.history==engine.history and actual.cycle==engine.cycle
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)


def test_smaller_limit_reset_recomputes_full_cache_and_nan_guard(cuda,native,monkeypatch):
    engine=fixture_engine()
    gpu=EffectiveCacheSession(capture_session(engine,0,native,max_attempts=17))
    gpu.run(attempt_chunk=1)
    engine.state.needs_level[:]=3.5
    gpu.reset(capture_session(engine,0,native,max_attempts=2))
    gpu.frozen_effective.fill(np.nan)
    result=gpu.run(attempt_chunk=1)
    normal,_=compare_session(engine,native,max_attempts=2,chunk=1)
    np.testing.assert_array_equal(result['trace'],cuda.asnumpy(normal.scratch['trace'])[:result['control'][0]])
    assert np.isfinite(cuda.asnumpy(gpu.frozen_effective)).all()
    assert gpu.frozen_effective.data.ptr==gpu.scratch['trace'].data.ptr+17*80
    with pytest.raises(ValueError,match='capacity'):
        gpu.reset(capture_session(engine,0,native,max_attempts=18))
    owner=EffectiveCacheBasketPopulation(engine)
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
