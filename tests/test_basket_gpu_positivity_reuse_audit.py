from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_need_positivity_probe import need_positivity_source
from emergent_money.basket_gpu_observation_sum_probe import CombinedObservationSumPopulation
from emergent_money.basket_gpu_positivity_reuse_audit import (MARKED,NAMES,INPUTS,
    audit_slots,audit_result,positivity_reuse_audit_source,PositivityReuseAuditPopulation)
from test_basket_gpu_session import cuda,native,fixture_engine
from test_basket_gpu_population import clone,network_engine
from test_basket_gpu_actor_graph_probe import (
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace as trace_gate)


def test_audit_strips_to_identical_source_and_barriers():
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    source=positivity_reuse_audit_source(normal,attempt_capacity=11)
    base=need_positivity_source(normal,predicate_mode='warp',parallel_selected=True)
    assert MARKED.sub('',source)==base
    assert source.count('__syncthreads')==base.count('__syncthreads')
    assert source.count('session_barrier(grid)')==base.count('session_barrier(grid)')
    assert 'trace+(long long)11*10' in source
    assert 'trace+(long long)max_attempts*10' not in source
    assert audit_slots(3)==len(NAMES)+(INPUTS+3)*3
    for capacity in (True,0,1.5):
        with pytest.raises(ValueError):
            positivity_reuse_audit_source(normal,attempt_capacity=capacity)
    with pytest.raises(ValueError):
        positivity_reuse_audit_source(normal.replace('bool indexes_active=control[0]>0;', ''),attempt_capacity=11)


def test_counters_reject_stale_or_invalid_reuse():
    assert not any(audit_result([0]*len(NAMES)).values())
    with pytest.raises(ValueError):
        audit_result([])
    for key in ('invalid_reuse','reuse_with_changed_inputs','need_invalidations','repeated_read_sets'):
        values=[0]*len(NAMES);values[NAMES.index(key)]=1
        with pytest.raises(AssertionError):
            audit_result(values)


@pytest.mark.parametrize('goods,friends,threads',[(3,4,64),(24,8,128),(100,30,128),
    (100,100,256),(129,8,128),(3,256,256)])
def test_every_attempt(native,cuda,monkeypatch,goods,friends,threads):
    trace_gate(native,cuda,monkeypatch,goods,friends,3,threads,PositivityReuseAuditPopulation)


@pytest.mark.parametrize('lowered_limit',[False,True])
def test_native_counters_refills_and_repeated_turns(native,cuda,lowered_limit):
    engine=network_engine(goods=24,friends=8)
    engine.state.friend_id[::2,::2]=-1
    engine.state.friend_sold[:,::3]=np.nextafter(np.float32(0),np.float32(1))
    oracle=clone(engine);gpu=PositivityReuseAuditPopulation(engine,actor_batch=4)
    if lowered_limit:
        gpu.max_attempts=2
    events=[(a,p) for a in (0,1,2,3,0,2,1) for p in range(5)]
    try:
        gpu.run_actor_events(events)
        counts=gpu.certificate_counts()
        assert counts['accepted_trades']>0
        assert counts['positive_proofs']>0
        actual=gpu.export_engine()
        assert counts['accepted_trades']==actual._accepted_trade_count
        assert counts['failed_trades']==actual._proposed_trade_count-actual._accepted_trade_count
        if not lowered_limit:
            native.run_basket_agent_events(oracle,events)
            assert not compare_states(actual,oracle)['mismatches']
            assert all(getattr(actual,n)==getattr(oracle,n) for n in COUNTERS)
        else:
            assert actual._proposed_trade_count<=2*2*7
            normal=CombinedObservationSumPopulation(clone(oracle),actor_batch=4)
            try:
                normal.max_attempts=2
                normal.run_actor_events(events)
                assert not compare_states(actual,normal.export_engine())['mismatches']
            finally:
                normal.close_graphs()
        with pytest.raises(ValueError,match='block rows'):
            gpu.run_actor_events(events,warp_rows=True)
    finally:
        gpu.close_graphs()


def test_three_cycles_reset_all_proofs(native,cuda):
    oracle=fixture_engine(goods=9,friends=4,reserve=.5)
    gpu=PositivityReuseAuditPopulation(clone(oracle),actor_batch=4)
    try:
        for _ in range(3):
            assert gpu.step()==oracle.step()
            actual=gpu.export_engine()
            assert not compare_states(actual,oracle)['mismatches']
            assert actual.history==oracle.history
            gpu.certificate_counts()
    finally:
        gpu.close_graphs()
