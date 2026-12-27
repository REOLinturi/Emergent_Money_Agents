from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_observation_prefix_probe import (
    ObservationPrefixBasketPopulation, install_observation_prefix, observation_prefix_source)
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session


def assert_valid_prefixes(gpu,cuda):
    starts=cuda.asnumpy(gpu.observation_start)
    prefixes=cuda.asnumpy(gpu.observation_prefix)
    valid=cuda.asnumpy(gpu.scratch['observation_valid'])
    ids=cuda.asnumpy(gpu.device['ids'])
    sold=cuda.asnumpy(gpu.device['sold'])
    tce=cuda.asnumpy(gpu.device['transparency'])
    for need in range(gpu.goods):
        assert starts[need]%8==0 and starts[need]<gpu.friends
        expected=np.zeros(4,np.float64)
        np.testing.assert_array_equal(prefixes[need,0],expected)
        for f in range(gpu.friends):
            if ids[f]>=0:
                expected[0]+=1;expected[2]+=float(sold[f,need])
                if float(sold[f,need])>0:
                    expected[1]+=1;expected[3]+=float(tce[f,need])
            if (f+1)%8==0 or f+1==gpu.friends:
                if valid[need] or f+1<=starts[need]:
                    np.testing.assert_array_equal(prefixes[need,(f+8)//8],expected)


def test_changed_or_repeated_source_fails():
    source=(Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    with pytest.raises(ValueError,match='anchor'):
        observation_prefix_source(observation_prefix_source(source))


@pytest.mark.parametrize('goods,friends',[(3,1),(17,7),(24,8),(24,9),(100,30),(100,100),(129,17)])
@pytest.mark.parametrize('deal',[1,2])
@pytest.mark.parametrize('chunk',[1,128])
def test_every_attempt_commit_and_clean_prefix_is_exact(cuda,native,goods,friends,deal,chunk):
    engine=fixture_engine(goods=goods,friends=friends)
    gpu=ResidentBasketSession(capture_session(engine,0,native,deal_type=deal))
    install_observation_prefix(gpu)
    compare_session(engine,native,reused=gpu,deal=deal,chunk=chunk)
    assert_valid_prefixes(gpu,cuda)


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_three_cycles_preserve_subnormal_and_very_different_summand_sizes(cuda,native,reserve):
    engine=fixture_engine(goods=9,friends=17,reserve=reserve)
    values=np.array([2**60,1,np.nextafter(np.float32(0),np.float32(1)),2**24,1e-6,3],np.float32)
    engine.state.friend_sold[:]=np.resize(values,engine.state.friend_sold.shape)
    gpu=ObservationPrefixBasketPopulation(engine)
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
        with gpu.stream:
            assert_valid_prefixes(gpu.session,cuda)


def test_prefixes_do_not_survive_reset_or_enlarge_attempt_capacity(cuda,native):
    engine=fixture_engine(goods=17,friends=17)
    gpu=ResidentBasketSession(capture_session(engine,0,native,max_attempts=17))
    install_observation_prefix(gpu)
    for seed,deal in [(19,1),(41,2),(2009,1)]:
        compare_session(fixture_engine(seed=seed,goods=17,friends=17),native,
            reused=gpu,max_attempts=17,deal=deal,chunk=1)
        assert_valid_prefixes(gpu,cuda)
    compare_session(engine,native,reused=gpu,max_attempts=2,chunk=1)
    assert_valid_prefixes(gpu,cuda)
    with pytest.raises(ValueError,match='capacity'):
        gpu.reset(capture_session(engine,0,native,max_attempts=18))


def test_nan_score_failure_keeps_authoritative_state_unpublished(cuda,native,monkeypatch):
    gpu=ObservationPrefixBasketPopulation(fixture_engine())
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


@pytest.mark.parametrize('rank,warp',[('sorted',False),('unsorted',True)])
def test_unsupported_layouts_fail_before_install(cuda,native,rank,warp):
    gpu=ResidentBasketSession(capture_session(fixture_engine(),0,native),rank_mode=rank,warp_rows=warp)
    with pytest.raises(ValueError,match='block rows'):
        install_observation_prefix(gpu)
