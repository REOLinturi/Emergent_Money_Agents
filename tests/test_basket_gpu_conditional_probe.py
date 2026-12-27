import numpy as np
import pytest

from emergent_money.basket_gpu_conditional_probe import ConditionalSession, ConditionalBasketPopulation
from emergent_money.cuda_conditional_graph_probe import validate_abi, expected_abi
from test_basket_gpu_session import cuda, native
import test_basket_gpu_row_publish_probe as session_gates
import test_basket_gpu_session as boundary_gates


@pytest.mark.parametrize('field', list(expected_abi()))
def test_host_abi_mismatch_rejected_before_graph_creation(field):
    abi = expected_abi()
    abi[field] += 1
    with pytest.raises(ValueError, match='ABI mismatch'):
        validate_abi(abi)


@pytest.mark.parametrize('goods,friends', [(3,8), (24,8), (100,30), (100,100), (129,8)])
@pytest.mark.parametrize('deal', [1,2])
@pytest.mark.parametrize('chunk,threads', [(1,64), (3,128), (128,256)])
def test_all_native_attempt_fields_and_caches(cuda,native,monkeypatch,goods,friends,deal,chunk,threads):
    monkeypatch.setattr(session_gates,'RowPublishSession',ConditionalSession)
    session_gates.test_every_attempt_and_field_native_parity(
        cuda,native,goods,friends,deal,chunk,threads)


@pytest.mark.parametrize('reserve',[0.,.5,2.])
def test_three_complete_small_cycles(cuda,native,monkeypatch,reserve):
    monkeypatch.setattr(session_gates,'RowPublishBasketPopulation',ConditionalBasketPopulation)
    session_gates.test_three_whole_cycles_reciprocal_links_reports_and_subnormals(cuda,native,reserve)


def test_reset_limit_empty_nan_and_capacity(cuda,native,monkeypatch):
    monkeypatch.setattr(session_gates,'RowPublishSession',ConditionalSession)
    monkeypatch.setattr(session_gates,'RowPublishBasketPopulation',ConditionalBasketPopulation)
    session_gates.test_smaller_limit_reset_empty_session_and_failed_publication(cuda,native,monkeypatch)


@pytest.mark.parametrize('threads',[64,128,256])
def test_global_ties(cuda,native,monkeypatch,threads):
    monkeypatch.setattr(boundary_gates,'ResidentBasketSession',ConditionalSession)
    boundary_gates.test_global_equal_score_winner_is_first_need_across_warps(native,cuda,threads,'unsorted')


@pytest.mark.parametrize('goods',[24,129])
@pytest.mark.parametrize('pairwise',[False,True])
@pytest.mark.parametrize('attempts',[1,2])
def test_refill_and_initial_invalidation(cuda,native,monkeypatch,goods,pairwise,attempts):
    monkeypatch.setattr(boundary_gates,'ResidentBasketSession',ConditionalSession)
    boundary_gates.test_post_commit_cache_crossings_and_first_trade_reset(native,cuda,goods,pairwise,attempts)
