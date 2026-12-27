from functools import partial

import pytest

from emergent_money.basket_gpu_warp_team_probe import WarpTeamBasketPopulation, WarpTeamLaunch
from test_basket_gpu_session import cuda, native
from test_basket_gpu_actor_graph_probe import (
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace as trace_gate)
from test_basket_gpu_observation_sum_probe import (
    test_turns_in_native_order_with_missing_contacts_wide_ranges_and_refill as turn_gate,
    test_three_cycles_reports_tiny_observations_and_empty_initial_contacts as cycle_gate,
    test_nan_score_stops_before_publication_next_stage_or_actor as failure_gate,
    test_completed_checkpoint_resumes_on_rust_and_reimports_into_candidate as resume_gate)


@pytest.mark.parametrize('blocks,threads', [(16,256), (32,128), (64,64)])
@pytest.mark.parametrize('goods,friends', [(3,4), (24,8), (100,100)])
def test_cooperative_every_attempt(native, cuda, monkeypatch, blocks, threads, goods, friends):
    cls = partial(WarpTeamBasketPopulation, team_blocks=blocks, team_threads=threads)
    trace_gate(native, cuda, monkeypatch, goods, friends, 128, 256, cls)


@pytest.mark.parametrize('goods,friends', [(3,256), (100,30), (100,100), (129,8)])
def test_missing_contacts_refills_and_repeated_turns(native, cuda, goods, friends):
    turn_gate(native, cuda, WarpTeamBasketPopulation, goods, friends)


def test_complete_cycles_and_no_postfailure_mutation(native, cuda):
    cycle_gate(native, cuda, WarpTeamBasketPopulation, False, .5)
    failure_gate(native, cuda, WarpTeamBasketPopulation)


def test_checkpoint_resume(native, cuda, tmp_path):
    resume_gate(native, cuda, tmp_path, WarpTeamBasketPopulation)


def test_invalid_geometry_before_import():
    for options in ({'team_blocks':True}, {'team_blocks':1}, {'team_blocks':101},
            {'team_blocks':64.}, {'team_threads':64.}, {'team_threads':512},
            {'team_threads':True}, {'blocks':64}, {'rank_mode':'sorted'}, {'warp_rows':True}):
        with pytest.raises(ValueError):
            WarpTeamBasketPopulation(None, **options)


def test_actual_occupancy_and_launch_translation(native, cuda, monkeypatch):
    from test_basket_gpu_population import network_engine
    gpu = WarpTeamBasketPopulation(network_engine(goods=24, friends=30))
    with pytest.raises(ValueError, match='logical 256'):
        gpu.run_actor_events([(0,0)], threads=64)
    assert isinstance(gpu.session.kernel, WarpTeamLaunch)
    assert gpu.stats['warp_team_actual_cooperative_grid_limit'] >= 64
    with pytest.raises(ValueError, match='validated grid'):
        gpu.session.kernel((32,), (256,), ())
    monkeypatch.setattr(cuda.cuda.driver, 'occupancyMaxActiveBlocksPerMultiprocessor', lambda *args:0)
    with pytest.raises(ValueError, match='actual compiled'):
        WarpTeamBasketPopulation(network_engine(goods=24, friends=30))
    gpu.close_graphs()
