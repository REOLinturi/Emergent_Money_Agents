from __future__ import annotations

import copy
import importlib.util
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import (
    COUNTERS, CowSnapshot, _task, _worker_setup, apply_result, array_fields, compare_states,
    native_binary_path, native_events, result_is_current, run_probe_cycle, staggered_events,
)
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module


def config(population=12, goods=6, acquaintances=4, seed=2009):
    return SimulationConfig(
        population=population, goods=goods, acquaintances=acquaintances,
        active_acquaintances=acquaintances, demand_candidates=goods,
        supply_candidates=goods, seed=seed, experimental_native_stage_math=True,
        experimental_agent_basket_planning=True, experimental_session_replan_after_trade=True,
        experimental_aspirational_stock_target=2.0, experimental_local_liquidity_stock_bias=1.0,
        experimental_transparency_learning_mode='recent-count',
        experimental_endogenous_standardization_strength=0.5,
    )


@pytest.fixture(autouse=True)
def require_event_native():
    native = _load_native_search_module()
    if native is None or not hasattr(native, 'run_basket_agent_events'):
        pytest.skip('Requires the isolated native event probe build')


def clone(engine):
    candidate = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    candidate.cycle = engine.cycle
    candidate.history = list(engine.history)
    return candidate


@pytest.mark.parametrize('seed', [2009, 2011, 2013])
def test_ordered_native_events_match_full_native_cycle(seed):
    reference = SimulationEngine.create(config(seed=seed))
    candidate = clone(reference)
    for _ in range(12):
        left = reference.step()
        right, _ = run_probe_cycle(candidate, 'sequential')
        assert not compare_states(reference, candidate)['mismatches']
        assert left == right


def test_new_event_core_matches_retained_native_binary():
    path = Path(__file__).parents[1] / 'src/_legacy_native_search/_legacy_native_search.pyd'
    if not path.exists():
        pytest.skip('No retained binary to cross-check')
    spec = importlib.util.spec_from_file_location('retained_probe._legacy_native_search', path)
    retained = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(retained)
    reference = SimulationEngine.create(config())
    candidate = clone(reference)
    for _ in range(40):
        retained.run_exact_cycle(reference)
        reference.cycle += 1
        snapshot = reference.snapshot_metrics()
        reference.state.market.total_stock_previous = snapshot.stock_total
        reference.history.append(snapshot)
        run_probe_cycle(candidate, 'sequential')
        assert not compare_states(reference, candidate)['mismatches']
        for name in COUNTERS:
            assert getattr(reference, name) == getattr(candidate, name)


@pytest.mark.parametrize('intervening_period_end', [False, True])
def test_score_validation_checks_effective_quotes_not_link_addresses(intervening_period_end):
    from dataclasses import replace
    engine = SimulationEngine.create(replace(config(), initial_transparency=1.0))
    engine.state.friend_id[:] = -1
    engine.state.friend_id[0] = [1, 2, 3, 4]
    engine.state.role[:] = 10
    engine.state.role[1, 1] = 11
    engine.state.purchase_price[:] = 1
    engine.state.sales_price[:] = 1
    engine.state.purchase_price[0, 0] = 2
    engine.state.stock[:] = 0
    engine.state.stock[0, 1] = 1e6
    engine.state.stock[1, 0] = 1e6
    engine.state.stock_limit[1, 1] = 1e6
    engine.state.transparency[:] = 1
    LegacyCycleRunner(engine)._reset_cycle_state()
    events = [(0, 0), (0, 1)] + ([(1, 4)] if intervening_period_end else []) + [(0, 3)]
    native_events(engine, events, score_lookahead=1)
    assert engine._accepted_trade_count > 0
    assert engine._static_score_probe_stats == (1, 2, 0)
    if intervening_period_end:
        assert engine._static_score_repair_probe_stats == (1, 1)
    else:
        assert 0 in engine.state.friend_id[1]
        assert engine._static_score_repair_probe_stats == (0, 0)


@pytest.mark.parametrize('width', [1, 2, 4, 8])
def test_ordered_shadow_keeps_agent_arrays_exact(width):
    initial = SimulationEngine.create(config())
    for _ in range(30):
        initial.step()
    reference, candidate = clone(initial), clone(initial)
    for _ in range(8):
        left, _ = run_probe_cycle(reference, 'sequential')
        right, stats = run_probe_cycle(candidate, 'ordered-shadow', width=width)
        comparison = compare_states(reference, candidate)
        assert comparison['agent_arrays_exact'], comparison
        assert left.accepted_trade_count == right.accepted_trade_count
        assert left.production_total == pytest.approx(right.production_total, rel=1e-12)
        for row in comparison['mismatches']:
            assert row['field'].startswith('market.')
            assert row['max_relative_diff'] < 1e-5
        assert stats['shadow_tasks'] == candidate.config.population


def test_shadow_preparation_never_changes_visible_state():
    engine = SimulationEngine.create(config())
    LegacyCycleRunner(engine)._reset_cycle_state()
    before = copy.deepcopy(engine.state)
    versions = np.zeros(engine.config.population, dtype=np.int64)
    result = _task((engine.config, engine.cycle, engine.state, versions, ((0, 0),)))
    for name, array in array_fields(engine.state):
        assert np.array_equal(array, dict(array_fields(before))[name])
    assert result_is_current(result, versions)
    apply_result(engine, result, versions)
    assert not np.array_equal(engine.state.stock[0], before.stock[0])


def test_changed_alternative_friend_invalidates_shadow_not_only_winning_dyad():
    engine = SimulationEngine.create(config())
    engine.state.friend_id[0] = np.array([1, 2, 3, 4], dtype=np.int32)
    LegacyCycleRunner(engine)._reset_cycle_state()
    versions = np.zeros(engine.config.population, dtype=np.int64)
    result = _task((engine.config, engine.cycle, engine.state, versions,
                    tuple((0, phase) for phase in range(5))))
    third = int(engine.state.friend_id[0, -1])
    assert third in result.reads
    versions[third] += 1
    assert not result_is_current(result, versions)
    with pytest.raises(ValueError, match='stale'):
        apply_result(engine, result, versions)


def test_staggered_width_one_is_reference():
    reference = SimulationEngine.create(config())
    candidate = clone(reference)
    for _ in range(15):
        left, _ = run_probe_cycle(reference, 'sequential')
        right, _ = run_probe_cycle(candidate, 'staggered', width=1)
        assert compare_states(reference, candidate)['agent_arrays_exact']
        assert left.accepted_trade_count == right.accepted_trade_count


def test_staggered_pipeline_does_not_prepare_entire_society_first(monkeypatch):
    engine = SimulationEngine.create(config(population=20))
    observed = []
    original = native_events

    def recording(target, events):
        observed.extend(events)
        return original(target, events)

    monkeypatch.setattr('emergent_money.agent_wave_probe.native_events', recording)
    run_probe_cycle(engine, 'staggered', width=8)
    first_consumption = next(index for index, (_, phase) in enumerate(observed) if phase == 1)
    prepared = {agent for agent, phase in observed[:first_consumption] if phase == 0}
    assert len(prepared) < engine.config.population
    # A rejected shadow may have been recomputed. Published agent-local phases
    # still complete once; final state must not contain open current needs.
    assert np.min(engine.state.stock) >= -1e-5
    assert np.min(engine.state.need) >= -1e-5


def test_invalid_events_do_not_mutate_state():
    engine = SimulationEngine.create(config())
    before = copy.deepcopy(engine.state)
    with pytest.raises(ValueError):
        native_events(engine, [(0, 0), (engine.config.population, 1)])
    for name, array in array_fields(engine.state):
        assert np.array_equal(array, dict(array_fields(before))[name])


def test_spawn_workers_use_real_isolated_native_tasks():
    reference = SimulationEngine.create(config())
    candidate = clone(reference)
    left, _ = run_probe_cycle(reference, 'sequential')
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn'),
                             initializer=_worker_setup, initargs=(1,)) as executor:
        right, stats = run_probe_cycle(candidate, 'ordered-shadow', width=4, executor=executor)
    assert stats['shadow_tasks'] == candidate.config.population
    assert stats['recomputed_tasks'] > 0
    assert compare_states(reference, candidate)['agent_arrays_exact']
    assert left.accepted_trade_count == right.accepted_trade_count


def test_full_accounting_counter_reset_prevents_duplicate_prior_cycle_totals():
    engine = SimulationEngine.create(config())
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    versions = np.zeros(engine.config.population, dtype=np.int64)
    result = _task((engine.config, engine.cycle, engine.state, versions, ((0, 0),)))
    assert all(name in result.counters for name in COUNTERS)
    reference = clone(engine)
    for name in COUNTERS:
        setattr(reference, name, 0)
    native_events(reference, ((0, 0),))
    assert result.counters['_cycle_need_total'] == reference._cycle_need_total
    assert engine._cycle_need_total == 0


@pytest.mark.parametrize('mode', ['ordered-shadow', 'staggered'])
def test_copy_on_write_transport_matches_full_copy_probe(mode):
    initial = SimulationEngine.create(config())
    for _ in range(25):
        initial.step()
    reference, candidate = clone(initial), clone(initial)
    for _ in range(5):
        left, _ = run_probe_cycle(reference, mode, width=4)
        right, _ = run_probe_cycle(candidate, mode, width=4, shared_snapshot=True, audit_scope=True)
        assert not compare_states(reference, candidate)['mismatches']
        assert left == right


def test_copy_on_write_worker_does_not_write_back_to_snapshot(tmp_path):
    engine = SimulationEngine.create(config())
    LegacyCycleRunner(engine)._reset_cycle_state()
    arena = CowSnapshot(engine.state, tmp_path, audit=True)
    before = arena.arrays['stock'].copy()
    versions = np.zeros(engine.config.population, dtype=np.int64)
    try:
        result = _task((engine.config, engine.cycle, arena.descriptor, versions, ((0, 0),)))
        assert np.array_equal(arena.arrays['stock'], before)
        assert np.array_equal(engine.state.stock, before)
        apply_result(engine, result, versions)
        arena.sync(engine.state, [0])
        assert np.array_equal(arena.arrays['stock'], engine.state.stock)
    finally:
        arena.close()


def test_spawn_workers_with_shared_snapshot_keep_agent_arrays_exact():
    reference = SimulationEngine.create(config())
    for _ in range(20):
        reference.step()
    candidate = clone(reference)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn'),
                             initializer=_worker_setup, initargs=(1,)) as executor:
        for _ in range(3):
            left, _ = run_probe_cycle(reference, 'sequential')
            right, _ = run_probe_cycle(candidate, 'ordered-shadow', width=4,
                executor=executor, shared_snapshot=True, audit_scope=True)
            assert compare_states(reference, candidate)['agent_arrays_exact']
            assert left.accepted_trade_count == right.accepted_trade_count


@pytest.mark.parametrize('width', [1, 4, 8, 16])
def test_staggered_event_oracle_matches_validated_shadow_publication(width):
    initial = SimulationEngine.create(config(population=24, goods=12, acquaintances=8))
    for _ in range(20):
        initial.step()
    shadow, oracle = clone(initial), clone(initial)
    for _ in range(8):
        left, _ = run_probe_cycle(shadow, 'staggered', width=width)
        right, _ = run_probe_cycle(oracle, 'staggered-events', width=width)
        assert compare_states(shadow, oracle)['agent_arrays_exact']
        assert left.accepted_trade_count == right.accepted_trade_count
        assert left.production_total == pytest.approx(right.production_total, rel=1e-12)


def test_event_schedule_completes_every_agent_in_local_order_without_global_barrier():
    events = list(staggered_events(100, 16))
    assert len(events) == 500
    for agent in range(100):
        assert [phase for actor, phase in events if actor == agent] == list(range(5))
    first_end = next(index for index, (_, phase) in enumerate(events) if phase == 4)
    assert sum(phase == 0 for _, phase in events[:first_end]) < 100
    assert [(agent, phase) for agent in range(10) for phase in range(5)] == list(staggered_events(10, 1))


def test_shared_snapshot_is_closed_when_native_work_fails(monkeypatch):
    engine = SimulationEngine.create(config())
    closed = []
    original = CowSnapshot.close

    def recording(self):
        closed.append(self.path)
        original(self)

    def fail(*args, **kwargs):
        raise RuntimeError('Injected worker failure')

    monkeypatch.setattr(CowSnapshot, 'close', recording)
    monkeypatch.setattr('emergent_money.agent_wave_probe._task', fail)
    with pytest.raises(RuntimeError, match='Injected'):
        run_probe_cycle(engine, 'ordered-shadow', shared_snapshot=True)
    assert len(closed) == 1
    assert not closed[0].exists()


@pytest.mark.parametrize('mode,oracle', [
    ('ordered-scores', 'sequential'), ('staggered-scores', 'staggered-events'),
])
@pytest.mark.parametrize('width', [1, 4, 16])
@pytest.mark.parametrize('seed', [2009, 2011, 2013])
def test_native_score_lookahead_preserves_all_state_and_accounting(mode, oracle, width, seed):
    initial = SimulationEngine.create(config(population=24, goods=12, acquaintances=8, seed=seed))
    for _ in range(40):
        initial.step()
    reference, candidate = clone(initial), clone(initial)
    refreshed = 0
    for _ in range(20):
        left, _ = run_probe_cycle(reference, oracle, width=width)
        right, stats = run_probe_cycle(candidate, mode, width=width)
        assert not compare_states(reference, candidate)['mismatches']
        assert left == right
        assert all(getattr(reference, name) == getattr(candidate, name) for name in COUNTERS)
        assert stats['score_plans_prepared'] > 0
        assert stats['score_cache_peak_agents'] <= width
        refreshed += stats['score_sessions_invalidated'] + stats['score_plans_repaired']
    if mode == 'ordered-scores' and width > 1:
        assert refreshed > 0
    else:
        assert stats['score_sessions_validated'] > 0


def test_score_lookahead_can_reuse_stock_changed_scores_without_stale_feasibility():
    reference = SimulationEngine.create(config(population=24, goods=12, acquaintances=8))
    for _ in range(70):
        reference.step()
    candidate = clone(reference)
    left, _ = run_probe_cycle(reference, 'sequential')
    right, stats = run_probe_cycle(candidate, 'ordered-scores', width=8)
    assert not compare_states(reference, candidate)['mismatches']
    assert left == right
    assert stats['score_sessions_validated'] > 0


def test_native_prepared_score_lists_keep_over_128_good_fallback_exact():
    reference = SimulationEngine.create(config(population=8, goods=129, acquaintances=4))
    for _ in range(10):
        reference.step()
    candidate = clone(reference)
    for _ in range(3):
        left, _ = run_probe_cycle(reference, 'sequential')
        right, stats = run_probe_cycle(candidate, 'ordered-scores', width=4)
        assert not compare_states(reference, candidate)['mismatches']
        assert left == right
        assert abs(stats['physical_balance_relative_error']) < 1e-5


def test_native_provenance_points_to_extension_not_python_package_wrapper():
    path = native_binary_path()
    assert path.exists()
    assert path.suffix in ('.pyd', '.so', '.dll', '.dylib')
