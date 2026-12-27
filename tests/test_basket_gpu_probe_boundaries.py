"""The same native tie/rounding/refill gates for each independent new probe."""
import numpy as np
import pytest

from emergent_money.basket_gpu_publication_probe import PublicationEpochSession
from emergent_money.basket_gpu_readonly_probe import ReadonlyInputSession
from emergent_money.basket_gpu_effective_cache_probe import EffectiveCacheSession
from emergent_money.basket_gpu_row_publish_probe import RowPublishSession
from emergent_money.basket_gpu_row_queue_probe import RowQueueSession
from test_basket_gpu_session import cuda,native
import test_basket_gpu_session as gates


PROBES=[PublicationEpochSession,ReadonlyInputSession,EffectiveCacheSession,
    RowPublishSession,RowQueueSession]


@pytest.mark.parametrize('probe',PROBES,ids=lambda cls:cls.__name__)
@pytest.mark.parametrize('threads',[64,128,256])
def test_global_ties_first_need_and_full_slot_key(cuda,native,monkeypatch,probe,threads):
    monkeypatch.setattr(gates,'ResidentBasketSession',probe)
    gates.test_global_equal_score_winner_is_first_need_across_warps(native,cuda,threads,'unsorted')


@pytest.mark.parametrize('probe',PROBES,ids=lambda cls:cls.__name__)
@pytest.mark.parametrize('initial',[0.,float(np.finfo(np.float32).tiny),float(2**24)])
@pytest.mark.parametrize('deal',[1,2])
def test_accounting_zero_tiny_large_float32_rounding(cuda,native,monkeypatch,probe,initial,deal):
    monkeypatch.setattr(gates,'ResidentBasketSession',probe)
    gates.test_independent_accounting_preserves_float32_rounding(native,cuda,initial,deal)


@pytest.mark.parametrize('probe',PROBES,ids=lambda cls:cls.__name__)
@pytest.mark.parametrize('goods',[24,129])
@pytest.mark.parametrize('pairwise',[False,True])
@pytest.mark.parametrize('attempts',[1,2])
def test_refill_exhaustion_crossings_and_initial_full_invalidation(cuda,native,monkeypatch,probe,goods,pairwise,attempts):
    monkeypatch.setattr(gates,'ResidentBasketSession',probe)
    gates.test_post_commit_cache_crossings_and_first_trade_reset(native,cuda,goods,pairwise,attempts)
