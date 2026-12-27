import numpy as np

from emergent_money.basket_gpu_quote_audit import AUDIT_SOURCE, numpy_reuse_counts, FrozenQuoteReusePopulation
from emergent_money.agent_wave_probe import compare_states, COUNTERS
from test_basket_gpu_session import cuda, native, fixture_engine


def test_reuse_audit_distinguishes_accepted_prices_and_all_quantity_attempts(cuda):
    rows=[(0,1,2,0),(1,2,3,0),(0,1,2,4),(0,1,2,0),(1,2,4,3),
        (1,2,3,0),(0,1,3,0),(0,1,2,0)]
    trace=np.zeros((len(rows),10),np.float64)
    trace[:,:4]=rows
    counts=cuda.zeros((2,5),cuda.uint64)
    kernel=cuda.RawKernel(AUDIT_SOURCE,'frozen_quote_reuse')
    kernel((1,),(128,),(cuda.asarray(trace),cuda.asarray(np.array([len(rows),0,1,1,0],np.int32)),
        counts,np.int32(9),np.int32(2)))
    actual=cuda.asnumpy(counts)
    np.testing.assert_array_equal(actual[0],np.zeros(5,np.uint64))
    np.testing.assert_array_equal(actual[1],numpy_reuse_counts(trace,9))
    np.testing.assert_array_equal(actual[1],np.array([8,6,2,2,1],np.uint64))


def test_read_only_audit_leaves_three_complete_cycles_exact(cuda,native):
    engine=fixture_engine(goods=9,friends=4)
    gpu=FrozenQuoteReusePopulation(engine)
    attempts=accepted=0
    for _ in range(3):
        a,b=gpu.step(),engine.step()
        actual=gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a==b and actual.cycle==engine.cycle and actual.history==engine.history
        assert all(getattr(actual,name)==getattr(engine,name) for name in COUNTERS)
        attempts+=actual._proposed_trade_count;accepted+=actual._accepted_trade_count
    with gpu.stream:
        counts=cuda.asnumpy(gpu.quote_audit_counts)
    assert int(counts[:,0].sum())==attempts and int(counts[:,1].sum())==accepted
    assert int(counts[:,4].sum())==6*engine.config.population
