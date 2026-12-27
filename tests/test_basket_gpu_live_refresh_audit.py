from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS, compare_states
from emergent_money.basket_gpu_live_refresh_audit import (
    LiveRefreshAuditPopulation, MARKED, NAMES, audit_result, audit_slots, live_refresh_audit_source)
from emergent_money.basket_gpu_observation_sum_probe import (
    CombinedObservationSumPopulation, observation_sum_source)
from test_basket_gpu_population import clone, network_engine
from test_basket_gpu_session import cuda, native, fixture_engine


def test_audit_preserves_every_executable_token_and_barrier():
    source = (Path(__file__).resolve().parents[1] /
        'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    base = observation_sum_source(source, 'combined')
    trial = live_refresh_audit_source(source, attempt_capacity=11)
    assert MARKED.sub('', trial) == base
    assert trial.count('__syncthreads') == base.count('__syncthreads')
    assert trial.count('session_barrier(grid)') == base.count('session_barrier(grid)')
    assert 'trace+(long long)11*10' in trial
    assert 'trace+(long long)max_attempts*10' not in trial
    assert audit_slots(3, 2) == 4 * len(NAMES) + 24 * 3
    with pytest.raises(ValueError):
        live_refresh_audit_source(source, attempt_capacity=True)
    with pytest.raises(ValueError):
        live_refresh_audit_source(source.replace('int reason=0;', 'int reason=1;'), attempt_capacity=11)


def test_counter_result_arena_and_invariants():
    assert audit_result([0] * (4 * len(NAMES)), 2)['surplus']['target_requests'] == 0
    with pytest.raises(ValueError):
        audit_result([], 2)
    bad = [0] * (2 * len(NAMES))
    bad[0] = 1
    with pytest.raises(AssertionError):
        audit_result(bad, 1)


@pytest.mark.parametrize('goods,friends,threads', [(3,4,64), (24,8,128),
    (100,30,128), (100,100,256), (129,8,128), (3,256,256)])
def test_live_refresh_every_attempt_preserves_normal_and_native(
        native, cuda, monkeypatch, goods, friends, threads):
    from test_basket_gpu_actor_graph_probe import (
        test_every_attempt_of_both_sessions_matches_normal_native_verified_trace)
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace(
        native, cuda, monkeypatch, goods, friends, 3, threads, LiveRefreshAuditPopulation)


@pytest.mark.parametrize('lowered_limit', [False, True])
def test_live_refresh_missing_contacts_subnormals_and_smaller_budget(native, cuda, lowered_limit):
    engine = network_engine(goods=24, friends=8)
    engine.state.friend_id[::2,::2] = -1
    engine.state.friend_sold[:,::3] = np.nextafter(np.float32(0), np.float32(1))
    normal = CombinedObservationSumPopulation(clone(engine), actor_batch=4)
    owner = LiveRefreshAuditPopulation(clone(engine), actor_batch=4)
    if lowered_limit:
        normal.max_attempts = owner.max_attempts = 2
    events = [(a,p) for a in (0,1,2,3,0,2,1) for p in range(5)]
    try:
        normal.run_actor_events(events)
        owner.run_actor_events(events)
        actual, expected = owner.export_engine(), normal.export_engine()
        assert not compare_states(actual, expected)['mismatches']
        assert all(getattr(actual, k) == getattr(expected, k) for k in COUNTERS)
        with owner.stream:
            counts = cuda.asnumpy(owner.refresh_counts).tolist()
        result = audit_result(counts, owner.session.blocks)
        assert result['consumption']['observation_refreshes'] == 0
        assert sum(s['selected_queries'] for s in result.values()) == actual._proposed_trade_count
        assert sum(s['selected_misses'] for s in result.values()) <= actual._proposed_trade_count
        if lowered_limit:
            assert actual._proposed_trade_count <= 2 * 2 * 7
        with pytest.raises(ValueError, match='block rows'):
            owner.run_actor_events(events, warp_rows=True)
        owner.session.warp_rows = True
        with pytest.raises(ValueError, match='block rows'):
            owner.run_actor_events(events)
        owner.session.warp_rows = False
    finally:
        normal.close_graphs()
        owner.close_graphs()


def test_live_refresh_three_periods_reports_history_and_continuation(native, cuda):
    oracle = fixture_engine(goods=9, friends=4, reserve=.5)
    owner = LiveRefreshAuditPopulation(clone(oracle), actor_batch=4)
    try:
        for _ in range(3):
            assert owner.step() == oracle.step()
            actual = owner.export_engine()
            assert not compare_states(actual, oracle)['mismatches']
            assert actual.history == oracle.history and actual.cycle == oracle.cycle
            assert all(getattr(actual, k) == getattr(oracle, k) for k in COUNTERS)
        with owner.stream:
            audit_result(cuda.asnumpy(owner.refresh_counts).tolist(), owner.session.blocks)
    finally:
        owner.close_graphs()
