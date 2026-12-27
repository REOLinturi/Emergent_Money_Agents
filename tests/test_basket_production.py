from __future__ import annotations

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from emergent_money import cli
from emergent_money.agent_wave_probe import COUNTERS, compare_states
from emergent_money.config import SimulationConfig
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle_native import _load_native_search_module, _run_native_cycle
from emergent_money.long_run import load_checkpoint, run_long_simulation, save_checkpoint


def configuration(seed=2009, **changes):
    return replace(SimulationConfig(population=48, goods=24, acquaintances=12,
        active_acquaintances=12, demand_candidates=24, supply_candidates=24, seed=seed,
        experimental_native_stage_math=True, experimental_agent_basket_planning=True,
        experimental_session_replan_after_trade=True,
        experimental_aspirational_stock_target=2.0,
        experimental_local_liquidity_stock_bias=1.0,
        experimental_exchange_media_reserve_bias=0.5,
        experimental_exchange_media_reserve_min_acceptance=1e-8,
        experimental_transparency_learning_mode='recent-count',
        experimental_endogenous_standardization_strength=0.5), **changes)


@pytest.fixture
def native():
    module = _load_native_search_module()
    if module is None or getattr(module, 'BASKET_SEARCH_ABI', 0) < 1:
        pytest.skip('Requires basket production ABI 1')
    return module


def step_mode(engine, monkeypatch, mode):
    monkeypatch.setenv('EM_NATIVE_BASKET_SEARCH', mode)
    return engine.step()


@pytest.mark.parametrize('seed', [2009, 2011, 2013])
def test_normal_bridge_preserves_complete_states_and_snapshots(native, monkeypatch, seed):
    left = SimulationEngine.create(configuration(seed))
    right = SimulationEngine(left.config, left.backend, copy.deepcopy(left.state))
    for _ in range(500):
        expected = step_mode(left, monkeypatch, 'reference')
        actual = step_mode(right, monkeypatch, 'auto')
        assert expected == actual
        assert not compare_states(left, right)['mismatches']
        assert all(getattr(left, name) == getattr(right, name) for name in COUNTERS)
        assert right._native_basket_execution['selected'] == 'optimized'
        assert left._native_basket_execution['selected'] == 'reference'


def test_more_than_128_goods_normal_bridge(native, monkeypatch):
    left = SimulationEngine.create(configuration(population=8, goods=129,
        acquaintances=4, active_acquaintances=4, demand_candidates=129, supply_candidates=129))
    right = SimulationEngine(left.config, left.backend, copy.deepcopy(left.state))
    for _ in range(5):
        assert step_mode(left, monkeypatch, 'reference') == step_mode(right, monkeypatch, 'optimized')
        assert not compare_states(left, right)['mismatches']


def test_invalid_or_unqualified_selection_fails_before_economic_mutation(native):
    engine = SimulationEngine.create(configuration(experimental_session_replan_after_trade=False))
    before = SimulationEngine(engine.config, engine.backend, copy.deepcopy(engine.state))
    engine._production_total = 17
    for mode in ('bad', 'optimized'):
        with pytest.raises(ValueError):
            native.run_exact_cycle(engine, basket_search=mode)
        assert not compare_states(before, engine)['mismatches']
        assert engine._production_total == 17
    native.run_exact_cycle(engine, basket_search='auto')
    assert engine._native_basket_execution['selected'] == 'reference'


def test_old_binary_requires_explicit_reference_for_qualified_model(monkeypatch):
    engine = SimpleNamespace(config=configuration())
    calls = []
    old = SimpleNamespace(run_exact_cycle=lambda item: calls.append(item))
    monkeypatch.delenv('EM_NATIVE_BASKET_SEARCH', raising=False)
    with pytest.raises(RuntimeError, match='rebuilding'):
        _run_native_cycle(old, engine)
    assert not calls
    monkeypatch.setenv('EM_NATIVE_BASKET_SEARCH', 'reference')
    _run_native_cycle(old, engine)
    assert calls == [engine]


def test_internal_type_error_does_not_retry_cycle(monkeypatch):
    calls = []

    def fail(engine, **kwargs):
        calls.append(kwargs)
        raise TypeError('internal failure after mutation')

    monkeypatch.setenv('EM_NATIVE_BASKET_SEARCH', 'auto')
    with pytest.raises(TypeError, match='internal'):
        _run_native_cycle(SimpleNamespace(BASKET_SEARCH_ABI=1, run_exact_cycle=fail),
            SimpleNamespace(config=configuration()))
    assert calls == [dict(basket_search='auto')]


@pytest.mark.parametrize('fail', [False, True])
def test_cli_mode_applies_to_resume_and_restores_environment(monkeypatch, fail):
    import os
    monkeypatch.setenv('EM_NATIVE_BASKET_SEARCH', 'reference')

    def run(args):
        assert args.resume_from == 'old-run'
        assert os.environ['EM_NATIVE_BASKET_SEARCH'] == 'optimized'
        if fail:
            raise RuntimeError('test')
        return 0

    monkeypatch.setattr(cli, '_run_args', run)
    args = ['--resume-from', 'old-run', '--native-basket-search', 'optimized']
    if fail:
        with pytest.raises(RuntimeError):
            cli.main(args)
    else:
        assert cli.main(args) == 0
    assert os.environ['EM_NATIVE_BASKET_SEARCH'] == 'reference'


def test_resume_between_modes_and_execution_metadata(native, monkeypatch, tmp_path):
    engine = SimulationEngine.create(configuration())
    for _ in range(5):
        step_mode(engine, monkeypatch, 'optimized')
    save_checkpoint(engine, tmp_path)
    metadata = json.loads((tmp_path / 'checkpoint_latest.json').read_text())
    assert metadata['native_basket_execution']['selected'] == 'optimized'
    resumed = load_checkpoint(tmp_path)
    assert resumed.config == engine.config
    for _ in range(5):
        assert step_mode(engine, monkeypatch, 'optimized') == step_mode(resumed, monkeypatch, 'reference')
        assert not compare_states(engine, resumed)['mismatches']
    monkeypatch.setenv('EM_NATIVE_BASKET_SEARCH', 'reference')
    summary = run_long_simulation(cycles=1, checkpoint_dir=tmp_path / 'continued', resume_from=tmp_path)
    assert summary['native_basket_execution']['selected'] == 'reference'


@pytest.mark.skipif(__import__('os').name != 'nt', reason='Windows process priority')
def test_worker_setup_really_selects_idle_priority(monkeypatch):
    import ctypes
    from ctypes import wintypes
    from emergent_money.agent_wave_probe import _worker_setup
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetPriorityClass.argtypes = [wintypes.HANDLE]
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    process = kernel.GetCurrentProcess()
    previous = kernel.GetPriorityClass(process)
    monkeypatch.setenv('RAYON_NUM_THREADS', '8')
    try:
        _worker_setup(8)
        assert kernel.GetPriorityClass(process) == 0x40
    finally:
        assert kernel.SetPriorityClass(process, previous)
