from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_actor_graph_probe import ActorGraphBasketPopulation
from emergent_money.basket_gpu_observation_sum_probe import observation_sum_source,CombinedObservationSumPopulation
from emergent_money.basket_gpu_observation_fused_probe import fused_observation_source
from emergent_money.basket_gpu_grid_wait_profile import (
    GRID_WAIT_BLOCK,grid_wait_profile_source,grid_wait_profile_result)
from emergent_money.agent_wave_probe import COUNTERS,compare_states
from emergent_money.legacy_cycle import LegacyCycleRunner
from test_basket_gpu_population import clone,network_engine
from test_basket_gpu_session import cuda,native,fixture_engine


@pytest.mark.parametrize('mode',[None,'guarded','skip-consumption','combined','fused'])
def test_grid_wait_source_is_reversible_without_new_barrier(monkeypatch,mode):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    from profile_basket_gpu_inner import instrument
    source=(root/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    if mode=='fused':source=fused_observation_source(source)
    elif mode:source=observation_sum_source(source,mode)
    base=instrument(source,observation_mode=mode)
    detailed=grid_wait_profile_source(base)
    assert GRID_WAIT_BLOCK.sub('',detailed)==base
    assert detailed.count('__syncthreads')==base.count('__syncthreads')
    assert detailed.count('session_barrier(grid)')==base.count('session_barrier(grid)')
    with pytest.raises(ValueError,match='anchor'):
        grid_wait_profile_source(base.replace('profile[6]+=now-mark','profile[99]+=now-mark'))


def test_grid_wait_result_invariants_and_wrong_arena():
    result=grid_wait_profile_result([30,20,2,40,30,2]*2,2,2)
    assert result['leader_seconds']==dict(search=30e-9,commit=40e-9)
    with pytest.raises(AssertionError):grid_wait_profile_result([30,20,2,40,30,1],1,2)
    with pytest.raises(AssertionError):grid_wait_profile_result([30,40,2,40,30,2],1,2)
    with pytest.raises(ValueError):grid_wait_profile_result([0],1,0)


@pytest.mark.parametrize('goods,friends',[(3,4),(24,8),(100,30),(100,100),(129,8),(3,256)])
@pytest.mark.parametrize('mode',[None,'combined'])
def test_readonly_grid_wait_matches_native_and_counts_every_iteration(
        native,cuda,monkeypatch,goods,friends,mode):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    from profile_basket_gpu_inner import install
    engine=network_engine(goods=goods,friends=friends)
    engine.state.friend_id[::2,::2]=-1
    engine.state.friend_sold[:,::3]=np.nextafter(np.float32(0),np.float32(1))
    LegacyCycleRunner(engine)._reset_cycle_state()
    oracle=clone(engine)
    cls=CombinedObservationSumPopulation if mode else ActorGraphBasketPopulation
    owner=cls(engine,actor_batch=4)
    profile,_=install(owner,observation_mode=mode,grid_wait_detail=True)
    events=[(a,p) for a in (0,1,2,3,0,2,1) for p in range(5)]
    native.run_basket_agent_events(oracle,events)
    owner.run_actor_events(events,threads=128,attempt_chunk=3)
    actual=owner.export_engine()
    assert not compare_states(actual,oracle)['mismatches']
    assert all(getattr(actual,k)==getattr(oracle,k) for k in COUNTERS)
    with owner.stream:values=cuda.asnumpy(profile)
    detail=grid_wait_profile_result(values[9+4*owner.session.blocks:],
        owner.session.blocks,int(values[7]))
    assert len(detail['blocks'])==owner.session.blocks
    assert values[7]>=actual._proposed_trade_count
    with pytest.raises(ValueError,match='independently'):
        install(owner,grid_wait_detail=True,transaction_detail=True)
    owner.close_graphs()


def test_grid_wait_arena_follows_capacity_when_attempt_limit_shrinks(native,cuda,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    from profile_basket_gpu_inner import install
    engine=network_engine()
    reference=CombinedObservationSumPopulation(clone(engine),actor_batch=4)
    owner=CombinedObservationSumPopulation(clone(engine),actor_batch=4)
    owner.max_attempts=reference.max_attempts=2
    profile,_=install(owner,observation_mode='combined',grid_wait_detail=True)
    assert owner.session._attempt_capacity>owner.max_attempts
    events=[(a,p) for a in (0,1,0) for p in range(5)]
    reference.run_actor_events(events);owner.run_actor_events(events)
    actual,expected=owner.export_engine(),reference.export_engine()
    assert not compare_states(actual,expected)['mismatches']
    assert all(getattr(actual,k)==getattr(expected,k) for k in COUNTERS)
    with owner.stream:values=cuda.asnumpy(profile)
    grid_wait_profile_result(values[9+4*owner.session.blocks:],owner.session.blocks,int(values[7]))
    reference.close_graphs();owner.close_graphs()


def test_grid_wait_three_complete_periods_reports_and_history(native,cuda,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    from profile_basket_gpu_inner import install
    oracle=fixture_engine(goods=9,friends=4,reserve=.5)
    owner=CombinedObservationSumPopulation(clone(oracle),actor_batch=4)
    install(owner,observation_mode='combined',grid_wait_detail=True)
    for _ in range(3):
        assert owner.step()==oracle.step()
        actual=owner.export_engine()
        assert not compare_states(actual,oracle)['mismatches']
        assert actual.history==oracle.history and actual.cycle==oracle.cycle
        assert all(getattr(actual,k)==getattr(oracle,k) for k in COUNTERS)
    owner.close_graphs()


@pytest.mark.parametrize('mode',[None,'combined'])
@pytest.mark.parametrize('goods,friends,chunk,threads',[
    (3,4,1,64),(24,8,3,128),(100,100,128,256)])
def test_grid_wait_every_attempt_matches_normal_and_native(
        native,cuda,monkeypatch,mode,goods,friends,chunk,threads):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    from profile_basket_gpu_inner import install
    from test_basket_gpu_actor_graph_probe import (
        test_every_attempt_of_both_sessions_matches_normal_native_verified_trace)
    base=CombinedObservationSumPopulation if mode else ActorGraphBasketPopulation
    class DetailedPopulation(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            install(self,observation_mode=mode,grid_wait_detail=True)
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace(
        native,cuda,monkeypatch,goods,friends,chunk,threads,DetailedPopulation)
