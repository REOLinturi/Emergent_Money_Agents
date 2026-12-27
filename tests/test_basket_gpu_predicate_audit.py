from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import compare_states, COUNTERS
from emergent_money.basket_gpu_predicate_audit import (
    CLASSIFY_SOURCE, PredicateAuditPopulation, audit_source, install_predicate_audit, key_first_source)
from emergent_money.basket_gpu_session import ResidentBasketSession, capture_session, specialize_session_source
from test_basket_gpu_session import cuda, native, fixture_engine, compare_session
from emergent_money.basket_gpu_probe_scratch import bind_trace_tail


def test_predicate_buckets_include_both_rejection_and_frontier_equality(cuda):
    source = CLASSIFY_SOURCE+'''
extern "C" __global__ void classify(const unsigned long long* keys,const bool* masks,
                                   unsigned long long frontier,int* output,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) output[i]=predicate_bucket(masks[i],keys[i]==~0ULL || keys[i]<frontier);
}
'''
    keys = np.array([0, 4, 5, 6, 2**64-1]*2, np.uint64)
    masks = np.array([False]*5+[True]*5, np.bool_)
    output = cuda.empty(10, cuda.int32)
    cuda.RawKernel(source, 'classify')((1,), (32,),
        (cuda.asarray(keys), cuda.asarray(masks), np.uint64(5), output, np.int32(10)))
    np.testing.assert_array_equal(cuda.asnumpy(output), [3, 3, 1, 1, 3, 4, 4, 2, 2, 4])


def test_audit_refuses_changed_or_repeated_composition():
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    with pytest.raises(ValueError, match='anchor'):
        audit_source(audit_source(source))
    with pytest.raises(ValueError, match='anchor'):
        key_first_source(key_first_source(source))


@pytest.mark.parametrize('capacity',[0,-1,True,1.5])
def test_fixed_trace_tail_refuses_invalid_capacity(capacity):
    with pytest.raises(ValueError,match='trace-tail'):
        bind_trace_tail('trace+(long long)max_attempts*10',capacity)


def test_smaller_attempt_limit_keeps_the_audit_tail_owned(cuda,native):
    engine=fixture_engine()
    gpu=ResidentBasketSession(capture_session(engine,0,native,max_attempts=17))
    counts=install_predicate_audit(gpu)
    compare_session(engine,native,reused=gpu,max_attempts=2,chunk=1)
    actual=cuda.asnumpy(counts)
    assert actual[:,0].sum()>0
    assert (actual[:,0]==actual[:,1:5].sum(axis=1)).all()


@pytest.mark.parametrize('goods,friends', [(3, 8), (24, 8), (100, 30), (100, 100), (129, 8)])
@pytest.mark.parametrize('deal', [1, 2])
@pytest.mark.parametrize('chunk', [1, 128])
def test_key_first_predicates_preserve_every_attempt(cuda, native, goods, friends, deal, chunk):
    engine = fixture_engine(goods=goods, friends=friends)
    gpu = ResidentBasketSession(capture_session(engine, 0, native, deal_type=deal))
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text(encoding='utf-8')
    code = specialize_session_source(key_first_source(source), goods, friends)
    gpu.kernel = cuda.RawKernel(code, 'basket_session',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'),
        enable_cooperative_groups=True)
    compare_session(engine, native, reused=gpu, deal=deal, chunk=chunk)


@pytest.mark.parametrize('deal', [1, 2])
@pytest.mark.parametrize('chunk', [1, 128])
def test_predicate_audit_preserves_every_attempt(cuda, native, deal, chunk):
    engine = fixture_engine()
    gpu = ResidentBasketSession(capture_session(engine, 0, native, deal_type=deal))
    counts = install_predicate_audit(gpu)
    compare_session(engine, native, reused=gpu, deal=deal, chunk=chunk)
    actual = cuda.asnumpy(counts)
    assert (actual[:, 0] == actual[:, 1:5].sum(axis=1)).all()
    assert (actual[:, 3:5].sum(axis=1) == actual[:, 6:8].sum(axis=1)).all()
    assert actual[2-deal].sum() == 0
    assert actual[deal-1, 0] > 0
    with pytest.raises(ValueError, match='capacity'):
        gpu.reset(capture_session(engine, 0, native, max_attempts=gpu._attempt_capacity+1))


@pytest.mark.parametrize('rank,warp', [('sorted', False), ('unsorted', True)])
def test_only_instrumented_normal_scan_is_allowed(cuda, native, rank, warp):
    gpu = ResidentBasketSession(capture_session(fixture_engine(), 0, native),
        rank_mode=rank, warp_rows=warp)
    with pytest.raises(ValueError, match='block-row'):
        install_predicate_audit(gpu)


def test_read_only_live_counts_leave_three_cycles_exact(cuda, native):
    engine = fixture_engine(goods=9, friends=4)
    gpu = PredicateAuditPopulation(engine)
    for _ in range(3):
        a, b = gpu.step(), engine.step()
        actual = gpu.export_engine()
        assert not compare_states(actual, engine)['mismatches']
        assert a == b and actual.cycle == engine.cycle and actual.history == engine.history
        assert all(getattr(actual, name) == getattr(engine, name) for name in COUNTERS)
    with gpu.stream:
        counts = gpu.cp.asnumpy(gpu.session.predicate_audit_counts)
    assert (counts[:, 0] == counts[:, 1:5].sum(axis=1)).all()
    assert (counts[:, 3:5].sum(axis=1) == counts[:, 6:8].sum(axis=1)).all()
    assert counts[:, 5].sum() > 0
