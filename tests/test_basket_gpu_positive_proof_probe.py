from pathlib import Path

import pytest

from emergent_money.basket_gpu_positive_proof_probe import (
    PositiveProofBasketPopulation,positive_proof_source)
from test_basket_gpu_session import cuda,native
from test_basket_gpu_actor_graph_probe import (
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace as trace_gate)
from test_basket_gpu_observation_sum_probe import (
    test_turns_in_native_order_with_missing_contacts_wide_ranges_and_refill as turn_gate,
    test_three_cycles_reports_tiny_observations_and_empty_initial_contacts as cycle_gate,
    test_nan_score_stops_before_publication_next_stage_or_actor as failure_gate,
    test_completed_checkpoint_resumes_on_rust_and_reimports_into_candidate as resume_gate,
    test_warp_rows_uses_original_ordered_observation_without_extra_warming as warp_gate)


def test_only_positive_bits_and_single_owner_after_row_barriers():
    normal=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    source=positive_proof_source(normal,attempt_capacity=11)
    assert source.count('s.positive_proof[need]=1;')==1
    assert source.count('s.positive_proof[g]=0;')==2
    assert source.index('if(deal==2 || target_valid[good]) return false;')<source.index('if(positive_proof[good]) return true;')
    assert source.index('chosen=row_minimum(chosen,reductions);')<source.index('s.positive_proof[need]=1;')
    assert 'double maximum=s.maximum_need(need,deal);' in source
    assert 'trace+(long long)11*10' in source
    assert 'trace+(long long)max_attempts*10' not in source
    for capacity in (True,0,1.5):
        with pytest.raises(ValueError):
            positive_proof_source(normal,attempt_capacity=capacity)
    with pytest.raises(ValueError):
        positive_proof_source(normal.replace('if(g==need || g==offer) {','if(g==need) {'),attempt_capacity=11)


@pytest.mark.parametrize('goods,friends',[(3,4),(24,8),(100,30),(100,100),(129,8),(3,256)])
@pytest.mark.parametrize('chunk,threads',[(1,64),(3,128),(128,256)])
def test_every_attempt(native,cuda,monkeypatch,goods,friends,chunk,threads):
    trace_gate(native,cuda,monkeypatch,goods,friends,chunk,threads,PositiveProofBasketPopulation)


@pytest.mark.parametrize('goods,friends',[(3,256),(100,30),(100,100),(129,8)])
def test_contacts_refills_and_repeated_actors(native,cuda,goods,friends):
    turn_gate(native,cuda,PositiveProofBasketPopulation,goods,friends)


@pytest.mark.parametrize('pairwise,reserve',[(False,0.),(False,.5),(True,.5)])
def test_cycles_and_bounded_attempts(native,cuda,pairwise,reserve):
    cycle_gate(native,cuda,PositiveProofBasketPopulation,pairwise,reserve)


def test_failure_resume_and_warp_fallback(native,cuda,tmp_path):
    failure_gate(native,cuda,PositiveProofBasketPopulation)
    resume_gate(native,cuda,tmp_path,PositiveProofBasketPopulation)
    warp_gate(native,cuda,PositiveProofBasketPopulation)


@pytest.mark.parametrize('extra',[
    ['--positive-proof','--observation-delta'],
    ['--positive-proof','--need-positivity'],
    ['--positive-proof-control','positivity'],
    ['--positive-proof','--need-positivity-parallel-selected']])
def test_benchmark_independent_control_options(monkeypatch,extra):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    import benchmark_basket_gpu_actor_graph as benchmark
    monkeypatch.setattr('sys.argv',['benchmark','--checkpoint','unused','--batches','8','--output','unused.json',*extra])
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code==2
