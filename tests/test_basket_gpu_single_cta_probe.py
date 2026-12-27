from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_single_cta_probe import (SingleCtaBasketPopulation,
    SingleCta512BasketPopulation, SingleCtaLaunch,
    WARP_PARTIAL_HELPERS, WARP_SUM_HELPER, single_cta_source)
from emergent_money.basket_gpu_observation_sum_probe import SUM_GUARD_HELPERS
from test_basket_gpu_session import cuda, native
from test_basket_gpu_actor_graph_probe import (
    test_every_attempt_of_both_sessions_matches_normal_native_verified_trace as trace_gate)
from test_basket_gpu_observation_sum_probe import (
    test_turns_in_native_order_with_missing_contacts_wide_ranges_and_refill as turn_gate,
    test_three_cycles_reports_tiny_observations_and_empty_initial_contacts as cycle_gate,
    test_nan_score_stops_before_publication_next_stage_or_actor as failure_gate,
    test_completed_checkpoint_resumes_on_rust_and_reimports_into_candidate as resume_gate)


def test_source_publication_barriers_and_bounded_geometry():
    source = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code = single_cta_source(source)
    assert '__syncthreads' not in WARP_SUM_HELPER + WARP_PARTIAL_HELPERS
    assert '__shared__' not in WARP_SUM_HELPER + WARP_PARTIAL_HELPERS
    assert 'if(deal!=2 && !observation_valid[need])' in code
    assert code.count('guarded_warp_observation_sum(sold,raw_tce,ids,G,F,need,') == 1
    assert 'if(gridDim.x==1) __syncthreads(); else grid.sync();' in code
    barrier = code.index('        session_barrier(grid);\n        // The winner')
    assert code.index('                dirty[need]=0;') < barrier < code.index('            Key winner=INVALID_KEY;')
    with pytest.raises(ValueError):
        single_cta_source(source.replace('if(!dirty[need]) continue;', 'if(false) continue;'))
    for options in ({'blocks': 2}, {'blocks': True}, {'rank_mode': 'sorted'}, {'warp_rows': True},
            {'single_cta_threads': True}, {'single_cta_threads': 1024},
            {'single_cta_threads': 512.}, {'blocks':1.}):
        with pytest.raises(ValueError):
            SingleCtaBasketPopulation(None, **options)


@pytest.mark.parametrize('friends', [1, 3, 30, 100, 129, 256])
@pytest.mark.parametrize('threads', [64, 128, 256, 512])
def test_independent_warps_sum_and_publish_without_block_collectives(cuda, friends, threads):
    # A ragged count makes some warps finish their rows earlier than others.
    goods = 37
    rng = np.random.default_rng(2021 + friends)
    sold = np.ldexp(rng.uniform(1., 1.999, (friends, goods)),
        rng.integers(-140, 100, (friends, goods))).astype(np.float32)
    tce = np.ldexp(rng.uniform(1., 1.999, sold.shape),
        rng.integers(-120, 10, sold.shape)).astype(np.float32)
    ids = np.ones(friends, np.int32)
    ids[1::5] = -1
    sold[:, 0] = 0.; sold[:, 1] = 1.; sold[:, 2] = -1.
    sold[:, 3] = np.nextafter(np.float32(0), np.float32(1))
    tce[:, 3] = .5
    sold[:, 4] = 1.; tce[:, 4] = -1.
    sold[:, 5] = 1.; tce[:, 5] = np.nan
    sold[:, 6] = np.inf; sold[:, 7] = np.nan
    # Near the any-tree-exact exponent bound, on both sides.
    limit = 29 - (friends-1).bit_length()
    sold[:, 8:10] = np.float32(1.+2**-23)
    sold[0, 8:10] = [np.float32(2**limit), np.float32(2**(limit+1))]
    sold[:, 10] = np.finfo(np.float32).max; tce[:, 10] = .7
    base = (Path(__file__).resolve().parents[1]/
        'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    conversion = base[base.index('__device__ double observation_count('):base.index('enum Field')]
    code = '#include <cuda_runtime.h>\n' + conversion + SUM_GUARD_HELPERS + WARP_PARTIAL_HELPERS + WARP_SUM_HELPER + r'''
extern "C" __global__ void litmus(const float *sold,const float *tce,const int *ids,
        double *out,double *ordered,int *flags,int G,int F) {
    const int lane=threadIdx.x%32,worker=threadIdx.x/32,workers=blockDim.x/32;
    for(int g=worker;g<G;g+=workers) {
        guarded_warp_observation_sum(sold,tce,ids,G,F,g,out+4*g,flags+2*g);
        __syncwarp();
        if(lane==0) {
            int known=0,accepting=0;double volume=0.,cost=0.;
            for(int f=0;f<F;++f) if(ids[f]>=0) {
                ++known;double v=observation_count(sold[f*G+g]);volume+=v;
                if(v>0.) {++accepting;cost+=(double)tce[f*G+g];}
            }
            ordered[4*g]=known;ordered[4*g+1]=accepting;
            ordered[4*g+2]=volume;ordered[4*g+3]=cost;
        }
    }
    // Mimic the controller reading all published warp results, including rows
    // produced by another warp and after independent variable-length loops.
    __syncthreads();
    if(threadIdx.x==0) for(int g=0;g<G;++g) {
        out[4*G+4*g]=out[4*g];out[4*G+4*g+1]=out[4*g+1];
        out[4*G+4*g+2]=out[4*g+2];out[4*G+4*g+3]=out[4*g+3];
    }
}'''
    kernel = cuda.RawKernel(code, 'litmus',
        options=('--std=c++17', '--fmad=false', '--ftz=false', '--prec-div=true'))
    out = cuda.empty(goods*8, cuda.float64)
    ordered = cuda.empty(goods*4, cuda.float64)
    flags = cuda.empty((goods, 2), cuda.int32)
    kernel((1,), (threads,), (cuda.asarray(sold), cuda.asarray(tce), cuda.asarray(ids),
        out, ordered, flags, np.int32(goods), np.int32(friends)))
    actual = cuda.asnumpy(out).reshape(2, goods, 4)
    expected = cuda.asnumpy(ordered).reshape(goods, 4)
    for copy in actual:
        np.testing.assert_array_equal(np.isnan(copy), np.isnan(expected))
        non_nan = ~np.isnan(expected)
        np.testing.assert_array_equal(copy[non_nan].view(np.uint64), expected[non_nan].view(np.uint64))
    enabled = cuda.asnumpy(flags)
    assert enabled[0, 0] and enabled[1, 0] and enabled[3, 0] and enabled[8, 0]
    assert not enabled[2, 0] and not enabled[4, 1] and not enabled[5, 1]
    if friends > 1:
        assert not enabled[9, 0]
    assert kernel.attributes['max_threads_per_block'] >= threads
    assert cuda.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(kernel.kernel.ptr, threads, 0) > 0


@pytest.mark.parametrize('goods,friends', [(3,4), (24,8), (100,100)])
@pytest.mark.parametrize('chunk,threads', [(1,64), (3,128), (128,256)])
def test_every_attempt_trace(native, cuda, monkeypatch, goods, friends, chunk, threads):
    trace_gate(native, cuda, monkeypatch, goods, friends, chunk, threads, SingleCtaBasketPopulation)


@pytest.mark.parametrize('goods,friends', [(3,256), (100,30), (100,100), (129,8)])
def test_missing_contacts_subnormals_refills_and_nonmonotonic_turns(native, cuda, goods, friends):
    turn_gate(native, cuda, SingleCtaBasketPopulation, goods, friends)


@pytest.mark.parametrize('pairwise,reserve', [(False,0.), (False,.5), (True,.5)])
def test_complete_reports_and_bounded_attempts(native, cuda, pairwise, reserve):
    cycle_gate(native, cuda, SingleCtaBasketPopulation, pairwise, reserve)


def test_nan_fails_before_publication(native, cuda):
    failure_gate(native, cuda, SingleCtaBasketPopulation)


def test_checkpoint_resume(native, cuda, tmp_path):
    resume_gate(native, cuda, tmp_path, SingleCtaBasketPopulation)


@pytest.mark.parametrize('goods,friends', [(3,4), (24,8), (100,100)])
def test_wide_every_attempt_trace(native, cuda, monkeypatch, goods, friends):
    trace_gate(native, cuda, monkeypatch, goods, friends, 128, 256, SingleCta512BasketPopulation)


def test_wide_complete_cycles_and_failure(native, cuda):
    cycle_gate(native, cuda, SingleCta512BasketPopulation, True, .5)
    failure_gate(native, cuda, SingleCta512BasketPopulation)


def test_wide_resume(native, cuda, tmp_path):
    resume_gate(native, cuda, tmp_path, SingleCta512BasketPopulation)


def test_wide_geometry_and_actual_occupancy_fail_closed(native, cuda, monkeypatch):
    from test_basket_gpu_population import network_engine
    gpu = SingleCta512BasketPopulation(network_engine(goods=24, friends=30))
    with pytest.raises(ValueError, match='logical 256'):
        gpu.run_actor_events([(0,0)], threads=128)
    with pytest.raises(ValueError, match='one block'):
        gpu.session.kernel((2,), (256,), ())
    assert isinstance(gpu.session.kernel, SingleCtaLaunch)
    assert gpu.session.kernel.attributes['max_threads_per_block'] >= 512
    assert cuda.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
        gpu.session.kernel.kernel.ptr, 512, 0) > 0
    monkeypatch.setattr(cuda.cuda.driver, 'occupancyMaxActiveBlocksPerMultiprocessor', lambda *args: 0)
    with pytest.raises(ValueError, match='cannot reside'):
        SingleCta512BasketPopulation(network_engine(goods=24, friends=30))
    gpu.close_graphs()
