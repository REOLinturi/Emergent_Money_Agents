from __future__ import annotations

import copy
from dataclasses import fields, is_dataclass, replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS, compare_states
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_session import FIELDS
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from test_basket_gpu_session import cuda, fixture_engine, native


def clone(engine):
    result = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    result.cycle, result.history = engine.cycle, copy.deepcopy(engine.history)
    for name in COUNTERS:
        setattr(result, name, getattr(engine, name))
    return result


def network_engine(seed=19, goods=24, friends=8):
    engine = fixture_engine(seed, goods, friends)
    s, rng = engine.state, np.random.default_rng(seed+123)
    # Full, directed, non-reciprocal links force replacement as well as lookup.
    for actor in range(engine.config.population):
        choices = np.delete(np.arange(engine.config.population), actor)
        s.friend_id[actor] = rng.choice(choices, friends, replace=False)
    s.friend_activity[:] = rng.integers(0, 5, s.friend_activity.shape)
    return engine


@pytest.mark.parametrize('seed', [19, 23, 2009])
@pytest.mark.parametrize('deal', [1, 2])
def test_ordered_population_commits_match_every_native_array(native, cuda, seed, deal):
    engine = network_engine(seed)
    frozen, oracle = clone(engine), clone(engine)
    gpu = ResidentBasketPopulation(engine)
    total = np.zeros(5, np.float64)
    for actor in [0, 4, 2, 0, 10, 6, 1]:
        actual = gpu.run_sessions([actor], deal_type=deal, attempt_chunk=3, threads=128)[0]
        expected = native.run_phenomenon_session_stage(LegacyCycleRunner(oracle), deal,
            np.array([actor], np.int32), gpu.max_attempts)
        assert actual == expected[:2]
        total += expected
        assert not compare_states(gpu.export_engine(), oracle)['mismatches']
    np.testing.assert_allclose(gpu.exchange_totals(), total, rtol=2e-14, atol=0)
    assert not compare_states(engine, frozen)['mismatches']
    assert gpu.stats['session_state_upload_bytes'] == 0
    assert gpu.stats['session_state_download_bytes'] == 0


def test_no_population_or_local_state_transfers_between_import_and_export(native, cuda, monkeypatch):
    engine = network_engine()
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    native.run_phenomenon_session_stage(LegacyCycleRunner(oracle), 1,
        np.array([0, 4, 2, 0], np.int32), gpu.max_attempts)
    original = cuda.asnumpy
    transfers = []
    def audited(value, *args, **kwargs):
        transfers.append((value.shape, value.dtype, value.nbytes))
        assert value.dtype in (np.dtype('int32'), np.dtype('uint32')) and value.size <= 5
        return original(value, *args, **kwargs)
    with monkeypatch.context() as audit:
        audit.setattr(cuda, 'asnumpy', audited)
        gpu.run_sessions([0, 4, 2, 0])
    assert transfers
    assert sum(t[2] for t in transfers) == gpu.stats['control_download_bytes']
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


@pytest.mark.parametrize('goods,friends', [(100, 30), (100, 100), (129, 12)])
def test_population_dimensions_and_missing_reciprocal_registration(native, cuda, goods, friends):
    engine = fixture_engine(goods=goods, friends=friends)
    oracle = clone(engine)
    gpu = ResidentBasketPopulation(engine)
    agents = np.array([0, 2, 0], np.int32)
    expected = native.run_phenomenon_session_stage(LegacyCycleRunner(oracle), 1,
        agents, gpu.max_attempts)
    gpu.run_sessions(agents)
    np.testing.assert_allclose(gpu.exchange_totals(), expected, rtol=2e-14, atol=0)
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


def test_every_array_owned_on_device_and_exports_independent(native, cuda):
    engine = fixture_engine()
    gpu = ResidentBasketPopulation(engine)
    def check(value):
        for field in fields(value):
            child = getattr(value, field.name)
            if is_dataclass(child):
                check(child)
            elif hasattr(child, 'dtype'):
                assert isinstance(child, cuda.ndarray)
    check(gpu.state)
    exported = gpu.export_engine()
    assert not compare_states(exported, engine)['mismatches']
    exported.state.stock.fill(123)
    engine.state.stock.fill(456)
    assert not np.all(gpu.export_state().stock == 123)
    assert not np.all(gpu.export_state().stock == 456)


def test_empty_noops_and_explicit_attempt_budget(native, cuda):
    engine = fixture_engine()
    engine.state.friend_id[:] = -1
    gpu = ResidentBasketPopulation(engine, max_attempts=2)
    assert gpu.run_sessions([]) == []
    assert gpu.run_sessions([0, 1], deal_type=2) == [(0, 0), (0, 0)]
    assert gpu.exchange_totals() == (0, 0, 0., 0., 0)
    assert not compare_states(gpu.export_engine(), engine)['mismatches']
    engine, oracle = network_engine(), network_engine()
    gpu = ResidentBasketPopulation(engine, max_attempts=2)
    expected = native.run_phenomenon_session_stage(LegacyCycleRunner(oracle), 1,
        np.array([0, 4, 2], np.int32), 2)
    gpu.run_sessions([0, 4, 2], attempt_chunk=1)
    np.testing.assert_allclose(gpu.exchange_totals(), expected, rtol=2e-14, atol=0)
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


@pytest.mark.parametrize('bad', ['duplicate', 'self', 'range', 'nonfinite', 'dtype', 'cap', 'replan'])
def test_invalid_import_fails_before_device_ownership(native, bad):
    engine = fixture_engine()
    if bad == 'duplicate': engine.state.friend_id[0, 1] = engine.state.friend_id[0, 2]
    if bad == 'self': engine.state.friend_id[0, 1] = 0
    if bad == 'range': engine.state.friend_id[0, 1] = engine.config.population
    if bad == 'nonfinite': engine.state.stock[0, 0] = np.inf
    if bad == 'dtype': engine.state.stock = engine.state.stock.astype(np.float64)
    if bad == 'cap': engine.config = replace(engine.config, active_acquaintances=2)
    if bad == 'replan': engine.config = replace(engine.config, experimental_session_replan_passes=2)
    with pytest.raises(ValueError): ResidentBasketPopulation(engine)


def test_invalid_schedule_no_mutation_and_failed_owner_cannot_continue(native, cuda, monkeypatch):
    engine = fixture_engine()
    gpu = ResidentBasketPopulation(engine)
    for kwargs in [dict(agents=[0, 999]), dict(agents=[0], deal_type=3),
                   dict(agents=[0], attempt_chunk=513), dict(agents=[0], threads=32)]:
        with pytest.raises(ValueError): gpu.run_sessions(**kwargs)
    assert not compare_states(gpu.export_engine(), engine)['mismatches']
    def failed(device, **kwargs): raise FloatingPointError('invalid score')
    monkeypatch.setattr(gpu.session.search, '_rebuild_scores', failed)
    with pytest.raises(FloatingPointError): gpu.run_sessions([0])
    with pytest.raises(RuntimeError, match='re-import'): gpu.run_sessions([0])
    with pytest.raises(RuntimeError, match='re-import'): gpu.export_state()


def test_deferred_score_failure_stops_before_commit(native, cuda, monkeypatch):
    engine = network_engine()
    gpu = ResidentBasketPopulation(engine)
    rebuild = gpu.session.search._rebuild_scores
    def corrupt_score(device, **kwargs):
        rebuild(device, **kwargs)
        gpu.session.search._invalid.fill(1)
    monkeypatch.setattr(gpu.session.search, '_rebuild_scores', corrupt_score)
    with pytest.raises(FloatingPointError, match='NaN score'):
        gpu.run_sessions([0])
    with gpu.stream:
        control = cuda.asnumpy(gpu.session.scratch['control'])
        np.testing.assert_array_equal(cuda.asnumpy(gpu.core),
            np.stack([getattr(engine.state, name) for name in FIELDS]))
    np.testing.assert_array_equal(control, [0, 0, 1, 1, 1])
    with pytest.raises(RuntimeError, match='re-import'):
        gpu.export_state()


@pytest.mark.parametrize('seed', [19, 23, 2009])
@pytest.mark.parametrize('basic_elastic', [True, False])
def test_prepare_exchange_produce_stays_resident_and_preserves_order(native, cuda, seed, basic_elastic):
    engine = network_engine(seed)
    engine.config = replace(engine.config, basic_round_elastic=basic_elastic)
    s, rng = engine.state, np.random.default_rng(seed+45)
    s.efficiency[:] = rng.uniform(.01, 20, s.efficiency.shape)
    s.purchased_last_period[:] = rng.uniform(0, 500, s.stock.shape)
    s.sold_last_period[:] = rng.uniform(0, 500, s.stock.shape)
    s.sold_this_period[:] = rng.uniform(0, 500, s.stock.shape)
    s.period_failure[:] = rng.choice([True, False], s.period_failure.shape)
    s.period_time_debt[:] = rng.uniform(-2, .5, s.period_time_debt.shape)*engine.config.cycle_time_budget
    s.time_remaining[:] = rng.choice([0., 1., engine.config.cycle_time_budget], s.time_remaining.shape)
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    runner = LegacyCycleRunner(oracle)
    for actor in [0, 4, 2, 0, 10, 6, 1]:
        gpu.prepare_consumption(actor)
        runner._prepare_agent_for_consumption(actor)
        actual = gpu.export_engine()
        assert not compare_states(actual, oracle)['mismatches']
        assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
        gpu.run_sessions([actor], deal_type=2)
        native.run_phenomenon_session_stage(runner, 2, np.array([actor], np.int32), gpu.max_attempts)
        gpu.produce_need(actor)
        runner._produce_need(actor)
        actual = gpu.export_engine()
        assert not compare_states(actual, oracle)['mismatches']
        assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
    assert gpu.metadata['cycle'] == actual.cycle == engine.cycle
    assert actual.history == engine.history


def test_stage_totals_preserve_trade_order_not_actor_reduction_groups(native, cuda):
    engine = network_engine(goods=100, friends=30)
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    agents = np.arange(engine.config.population, dtype=np.int32)
    expected = native.run_phenomenon_session_stage(LegacyCycleRunner(oracle), 1,
        agents, gpu.max_attempts)
    gpu.run_sessions(agents)
    actual = gpu.exchange_totals()
    assert actual[:3] == expected[:3]
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=0)
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


def test_stages_require_native_contract_and_invalid_actors_do_not_mutate(native, cuda):
    engine = fixture_engine()
    engine.config = replace(engine.config, experimental_native_stage_math=False)
    gpu = ResidentBasketPopulation(engine)
    for function in (gpu.prepare_consumption, gpu.produce_need):
        with pytest.raises(ValueError, match='stage-math'): function(0)
        with pytest.raises(ValueError, match='in-range'): function(999)
    assert not compare_states(gpu.export_engine(), engine)['mismatches']


def test_async_device_errors_at_reporting_boundary_poison_owner(native, cuda, monkeypatch):
    gpu = ResidentBasketPopulation(fixture_engine())
    def fail(*args, **kwargs): raise RuntimeError('device failure')
    monkeypatch.setattr(cuda, 'asnumpy', fail)
    with pytest.raises(RuntimeError, match='device failure'): gpu.exchange_totals()
    with pytest.raises(RuntimeError, match='re-import'): gpu.run_sessions([0])


def test_zero_production_does_not_erase_decayed_subnormal_history(native, cuda):
    engine = fixture_engine()
    engine.state.time_remaining[0] = 0.
    engine.state.recent_production[0] = np.nextafter(np.float32(0), np.float32(1))
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    gpu.produce_need(0)
    LegacyCycleRunner(oracle)._produce_need(0)
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)


@pytest.mark.parametrize('seed', [19, 23, 2009])
@pytest.mark.parametrize('mode', ['legacy-volume', 'recent-count'])
@pytest.mark.parametrize('strength', [0., .5])
def test_all_actor_phases_preserve_prices_roles_memories_and_order(native, cuda, seed, mode, strength):
    engine = network_engine(seed)
    engine.cycle = 3000
    engine.config = replace(engine.config, experimental_transparency_learning_mode=mode,
        experimental_endogenous_standardization_strength=strength,
        experimental_storage_class_mode='mod3')
    s, rng = engine.state, np.random.default_rng(seed+47)
    s.efficiency[:] = rng.uniform(.01, 20, s.efficiency.shape)
    s.time_remaining[:] = rng.uniform(-1, 100, s.time_remaining.shape)
    s.period_time_debt[:] = rng.uniform(-200, 20, s.period_time_debt.shape)
    s.purchase_times[:] = rng.integers(0, 8, s.purchase_times.shape)
    s.sales_times[:] = rng.integers(0, 8, s.sales_times.shape)
    s.sum_period_sales_value[:] = rng.uniform(0, 20, s.stock.shape)
    s.sum_period_purchase_value[:] = rng.uniform(0, 20, s.stock.shape)
    s.reputation_product_experience[:] = rng.uniform(0, 20, s.stock.shape)
    s.reputation_seller_activity[:] = rng.uniform(0, 20, s.stock.shape)
    s.reputation_seller_breadth[:] = rng.uniform(0, 1, s.stock.shape)
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    events = [(actor, phase) for actor in [0, 4, 2, 10, 6, 1] for phase in range(5)]
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events, attempt_chunk=3, threads=128)
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
    assert actual.cycle == engine.cycle and actual.history == engine.history


@pytest.mark.parametrize('goods,friends', [(100, 30), (100, 100), (129, 12)])
def test_full_actor_prefixes_large_dimensions(native, cuda, goods, friends):
    engine = network_engine(goods=goods, friends=friends)
    LegacyCycleRunner(engine)._reset_cycle_state()
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    events = [(actor, phase) for actor in [0, 2, 4] for phase in range(5)]
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events)
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)


def test_all_phases_keep_state_resident(native, cuda, monkeypatch):
    engine = network_engine()
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    events = [(actor, phase) for actor in [0, 2, 4] for phase in range(5)]
    native.run_basket_agent_events(oracle, events)
    original = cuda.asnumpy
    def audited(value, *args, **kwargs):
        assert value.dtype in (np.dtype('int32'), np.dtype('uint32')) and value.size <= 5
        return original(value, *args, **kwargs)
    with monkeypatch.context() as audit:
        audit.setattr(cuda, 'asnumpy', audited)
        gpu.run_actor_events(events)
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


def test_invalid_actor_events_do_not_start_a_partial_batch(native, cuda):
    engine = fixture_engine()
    gpu = ResidentBasketPopulation(engine)
    for events in [[(0, 0), (999, 1)], [(0, 5)], [(0, .5)], [(0,)], [None]]:
        with pytest.raises(ValueError): gpu.run_actor_events(events)
    gpu.run_actor_events([])
    assert not compare_states(gpu.export_engine(), engine)['mismatches']


def test_sampled_phase_profiling_preserves_results(native, cuda):
    engine = fixture_engine()
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    events = [(actor, phase) for actor in [0, 2] for phase in range(5)]
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events, profile_actors=[0, 2])
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert all(getattr(actual, name) == getattr(oracle, name) for name in COUNTERS)
    assert gpu.stats['profiled_phase_samples'] == dict.fromkeys(range(5), 2)
    assert all(seconds >= 0 for seconds in gpu.stats['phase_timeline_seconds'].values())
    assert gpu.stats['profiled_sessions'] == 4
    assert gpu.stats['profiled_session_launches'] >= 4
    assert all(seconds >= 0 for seconds in gpu.stats['session_component_timeline_seconds'].values())
    assert gpu.stats['sampled_kernel_launches'] == gpu.stats['profiled_session_launches']
    assert gpu.stats['sampled_kernel_dispatch_seconds'] > 0
    assert 'excludes control readback' in gpu.stats['kernel_dispatch_scope']


def test_invalid_profile_actor_does_not_mutate_state(native, cuda):
    engine = fixture_engine()
    gpu = ResidentBasketPopulation(engine)
    with pytest.raises(ValueError, match='Profiled actors'):
        gpu.run_actor_events([(0, 0)], profile_actors=[engine.config.population])
    assert not compare_states(gpu.export_engine(), engine)['mismatches']


def test_period_decay_keeps_subnormal_histories_and_empty_friend_rows(native, cuda):
    engine = fixture_engine()
    engine.config = replace(engine.config, experimental_transparency_learning_mode='recent-count',
        experimental_endogenous_standardization_strength=.5)
    engine.state.friend_id[:] = -1
    engine.state.time_remaining[:] = 0
    tiny = np.nextafter(np.float32(0), np.float32(1))
    for name in ('recent_production', 'recent_sales', 'recent_purchases', 'recent_inventory_inflow',
                 'recent_purchase_value', 'recent_sales_value', 'recent_inventory_inflow_value',
                 'friend_activity', 'friend_purchased', 'friend_sold'):
        getattr(engine.state, name)[:] = tiny
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    native.run_basket_agent_events(oracle, [(0, 4)])
    gpu.run_actor_events([(0, 4)])
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


@pytest.mark.parametrize('seed', [0, 2021, -17])
@pytest.mark.parametrize('friends', [8, 12])
def test_native_friend_draw_sequence_direction(native, cuda, seed, friends):
    engine = network_engine(seed=19, friends=friends)
    engine.config = replace(engine.config, seed=seed, experimental_standardization_mode='none')
    engine.cycle = 5000
    engine.state.time_remaining[:] = 0
    engine.state.need[:] = 0
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    for actor in [0, 2, 4, 1, 0, 2]:
        native.run_basket_agent_events(oracle, [(actor, 2)])
        gpu.run_actor_events([(actor, 2)])
        assert not compare_states(gpu.export_engine(), oracle)['mismatches']


def test_friend_renewal_has_no_candidate_when_every_peer_already_known(native, cuda):
    config = replace(fixture_engine().config, population=9, acquaintances=8, active_acquaintances=8)
    engine = SimulationEngine.create(config)
    for actor in range(9):
        engine.state.friend_id[actor] = np.delete(np.arange(9), actor)
    engine.state.time_remaining[:] = 0
    engine.state.need[:] = 0
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    events = [(actor, 2) for actor in range(9)]
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events)
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


@pytest.mark.parametrize('debt', [-4.089549438285546e-41, 4.089549438285546e-41])
def test_subnormal_debt_matches_halving_and_period_close(native, cuda, debt):
    engine = fixture_engine()
    engine.state.time_remaining[:] = 0
    engine.state.need[:] = 0
    engine.state.period_time_debt[:] = np.float32(debt)
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    events = [(0, 2), (0, 4)]
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events)
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


def subnormal_contact_activity_engine():
    engine = network_engine()
    s, n = engine.state, engine.config.population
    for actor in range(1, n):
        s.friend_id[actor] = [peer for peer in range(1, n) if peer != actor][:engine.config.acquaintances]
    tiny = np.nextafter(np.float32(0), np.float32(1))
    s.friend_activity[:] = tiny * np.float32(4)
    s.friend_activity[:, 1:3] = tiny
    return engine


def test_renewal_keeps_first_minimum_for_subnormal_activity(native, cuda):
    engine = subnormal_contact_activity_engine()
    s = engine.state
    s.time_remaining[:] = 0
    s.need[:] = 0
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    native.run_basket_agent_events(oracle, [(0, 2)])
    changed = np.argwhere(oracle.state.friend_id != s.friend_id)
    assert changed.shape == (1, 2) and changed[0, 1] == 1
    gpu.run_actor_events([(0, 2)])
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']


def test_reciprocal_trade_link_keeps_first_minimum_for_subnormal_activity(native, cuda):
    engine = subnormal_contact_activity_engine()
    oracle, gpu = clone(engine), ResidentBasketPopulation(engine)
    expected = native.run_phenomenon_session_stage(LegacyCycleRunner(oracle), 1,
        np.array([0], np.int32), gpu.max_attempts)
    assert expected[1] > 0
    changed = np.argwhere(oracle.state.friend_id != engine.state.friend_id)
    assert len(changed) > 0 and np.all(changed[:, 1] == 1)
    gpu.run_sessions([0])
    assert not compare_states(gpu.export_engine(), oracle)['mismatches']
    np.testing.assert_allclose(gpu.exchange_totals(), expected, rtol=2e-14, atol=0)
