from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS, compare_states
from emergent_money.basket_gpu_actor_graph_probe import (ActorGraphBasketPopulation,
    ActorTurnGraph, KERNEL_SIGNATURE, device_index_source)
from emergent_money.cuda_conditional_graph_probe import local_driver_api
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.basket_gpu_score_reuse_probe import (ScoreReuseBasketPopulation,
    GuardedScoreReuseBasketPopulation)
from emergent_money.basket_gpu_exact_budget_probe import ExactBudgetBasketPopulation
from emergent_money.basket_gpu_breadth_probe import BreadthTableBasketPopulation
from emergent_money.basket_gpu_observation_sum_probe import (ObservationSumBasketPopulation,
    SkipConsumptionObservationPopulation,CombinedObservationSumPopulation)
from emergent_money.basket_gpu_observation_fused_probe import FusedObservationBasketPopulation
from emergent_money.basket_gpu_common_update_gate_probe import CommonUpdateGateBasketPopulation
from emergent_money.basket_gpu_accepted_commit_probe import AcceptedCommitBasketPopulation
from emergent_money.basket_gpu_live_bounds_probe import LiveBoundsBasketPopulation
from emergent_money.basket_gpu_frontier_certificate_probe import FrontierCertificateBasketPopulation
from emergent_money.basket_gpu_empty_consumption_probe import (EmptyConsumptionBasketPopulation,
    FusedEmptyConsumptionBasketPopulation,ScreenedConsumptionBasketPopulation)
from emergent_money.legacy_cycle import LegacyCycleRunner
from test_basket_gpu_population import clone, network_engine
from test_basket_gpu_session import cuda, native, fixture_engine


def turns(agents):
    return [(a, p) for a in agents for p in range(5)]


@pytest.mark.parametrize('filename', ['basket_population_kernel.cu', 'basket_population_stages.cu',
    'basket_population_period.cu', 'wave_score_kernel.cu'])
def test_only_scalar_loading_and_failure_guard_changes(filename):
    source = (Path(__file__).resolve().parents[1]/'src/emergent_money/backend'/filename).read_text()
    code, positions = device_index_source(source, actor_required=filename != 'wave_score_kernel.cu')
    assert len(positions) == len(KERNEL_SIGNATURE.findall(source))
    body_only = KERNEL_SIGNATURE.sub('', code)
    body_only = body_only.replace('\n    if (turn[2]) return;', '')
    body_only = body_only.replace('\n    const int actor=turn[0];', '')
    body_only = body_only.replace('\n    const unsigned long long cycle=*cycle_state;', '')
    assert body_only == KERNEL_SIGNATURE.sub('', source)
    with pytest.raises(ValueError):
        device_index_source(code, actor_required=filename != 'wave_score_kernel.cu')


@pytest.mark.parametrize('goods,friends', [(3,4), (24,8), (100,30), (100,100), (129,8)])
@pytest.mark.parametrize('batch', [1,4,8])
@pytest.mark.parametrize('chunk,threads', [(1,64), (3,128), (128,256)])
def test_complete_turns_match_rust_in_original_order(native, cuda, goods, friends, batch, chunk, threads):
    engine = network_engine(goods=goods, friends=friends)
    engine.cycle = 501
    LegacyCycleRunner(engine)._reset_cycle_state()
    oracle, gpu = clone(engine), ActorGraphBasketPopulation(engine, actor_batch=batch)
    events = turns([0,1,2,3,4,5,0,2,1])
    native.run_basket_agent_events(oracle, events)
    gpu.run_actor_events(events, attempt_chunk=chunk, threads=threads)
    actual = gpu.export_engine()
    assert not compare_states(actual, oracle)['mismatches']
    assert all(getattr(actual, n) == getattr(oracle, n) for n in COUNTERS)
    assert actual.cycle == engine.cycle and actual.history == engine.history
    assert gpu.stats['sessions'] == 2*9
    assert gpu.stats['actor_graph_launches'] <= 9
    gpu.close_graphs()


@pytest.mark.parametrize('batch', [1,4,8])
@pytest.mark.parametrize('strength', [0.,.5])
def test_three_complete_cycles_reports_history_reuse_and_live_cycle(native,cuda,batch,strength):
    engine = fixture_engine(goods=9, friends=4)
    engine.config = replace(engine.config, experimental_endogenous_standardization_strength=strength,
        experimental_transparency_learning_mode='recent-count', experimental_storage_class_mode='mod3')
    engine.state.friend_sold[:,::2] = np.nextafter(np.float32(0), np.float32(1))
    gpu = ActorGraphBasketPopulation(engine, actor_batch=batch)
    graph = None
    for _ in range(3):
        a,b = gpu.step(), engine.step()
        actual = gpu.export_engine()
        assert not compare_states(actual,engine)['mismatches']
        assert a == b and actual.history == engine.history and actual.cycle == engine.cycle
        assert all(getattr(actual,n) == getattr(engine,n) for n in COUNTERS)
        if graph is not None:
            assert gpu._actor_graph is graph
        graph = gpu._actor_graph
    gpu.close_graphs()
    assert graph.closed
    gpu.close_graphs()


def test_only_compact_status_readback_and_no_import_mutation(native,cuda,monkeypatch):
    engine = network_engine()
    frozen = clone(engine)
    gpu = ActorGraphBasketPopulation(engine, actor_batch=4)
    events = turns(range(8))
    original, transfers = cuda.asnumpy, []
    def audit(value,*args,**kwargs):
        transfers.append(value.nbytes)
        assert value.dtype == np.int32 and value.shape == (6,)
        return original(value,*args,**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(cuda,'asnumpy',audit)
        gpu.run_actor_events(events)
    assert transfers == [24,24]
    assert gpu.stats['control_download_bytes'] == sum(transfers)
    assert not compare_states(engine,frozen)['mismatches']
    gpu.close_graphs()


def test_fail_closed_before_scatter_next_stage_and_next_actor(native,cuda):
    engine = network_engine()
    expected = ResidentBasketPopulation(engine)
    with expected.stream:
        expected.state.sales_price[0,:] = np.nan
    expected.prepare_consumption(0)
    expected.stream.synchronize()
    gpu = ActorGraphBasketPopulation(engine, actor_batch=4)
    with gpu.stream:
        gpu.state.sales_price[0,:] = np.nan
    with pytest.raises(FloatingPointError,match='NaN score'):
        gpu.run_actor_events(turns(range(4)))
    with gpu.stream:
        assert int(cuda.asnumpy(gpu._actor_graph.turn)[3]) == 0
        core = cuda.asnumpy(gpu.core)
        wanted = cuda.asnumpy(expected.core)
        np.testing.assert_array_equal(core,wanted)
        np.testing.assert_array_equal(cuda.asnumpy(gpu.state.friend_id),cuda.asnumpy(expected.state.friend_id))
    with pytest.raises(RuntimeError,match='re-import'):
        gpu.export_engine()
    with pytest.raises(RuntimeError,match='re-import'):
        gpu.run_actor_events(turns([1]))
    gpu.close_graphs()


def test_stopped_request_replay_geometry_rebuild_and_invalid_input(native,cuda):
    engine = network_engine()
    gpu = ActorGraphBasketPopulation(engine)
    for events in [[(0,0),(999,1)],[(0,5)],[(0,.5)],[(0,)],[None]]:
        with pytest.raises(ValueError):
            gpu.run_actor_events(events)
    assert not compare_states(gpu.export_engine(),engine)['mismatches']
    gpu.run_actor_events(turns([0]))
    graph = gpu._actor_graph
    before = gpu.export_engine()
    with gpu.stream:
        control = graph.run(1,1,stop=True)
    assert control[3] == control[2] == 0
    assert not compare_states(gpu.export_engine(),before)['mismatches']
    for first,count in [(0,0),(0,9),(-1,1),(gpu.population,1),(True,1)]:
        with pytest.raises(ValueError):
            graph.run(first,count)
    gpu.run_actor_events(turns([1]),attempt_chunk=3,threads=128)
    assert graph.closed and gpu._actor_graph is not graph
    gpu.close_graphs()


@pytest.mark.parametrize('batch', [0,9,True,1.5])
def test_bad_batch_rejected_before_import(batch):
    with pytest.raises(ValueError,match='actor_batch'):
        ActorGraphBasketPopulation(None,actor_batch=batch)


def test_host_score_validation_rejected_before_import():
    with pytest.raises(ValueError,match='device score validation'):
        ActorGraphBasketPopulation(None,defer_score_validation=False)


def test_changed_kernel_identity_rebuilds_instead_of_replaying_old_kernel(native,cuda):
    gpu = ActorGraphBasketPopulation(network_engine())
    gpu.run_actor_events(turns([0]))
    old = gpu._actor_graph
    source = (Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_session_kernel.cu').read_text()
    code = 'typedef unsigned long long Key;\n' + re_session_signature(source) + (
        '{ if(blockIdx.x==0 && threadIdx.x==0) { control[2]=1; control[4]=1; } }')
    gpu.session.kernel = cuda.RawKernel(code,'basket_session',enable_cooperative_groups=True)
    with pytest.raises(FloatingPointError,match='NaN score'):
        gpu.run_actor_events(turns([1]))
    assert old.closed and gpu._actor_graph is not old
    gpu.close_graphs()


@pytest.mark.parametrize('failure', ['instantiate', 'occupancy'])
def test_api_resource_failure_cleanup_and_default_source_unchanged(native,cuda,monkeypatch,failure):
    import emergent_money.basket_gpu_actor_graph_probe as module
    gpu = ActorGraphBasketPopulation(fixture_engine())
    before = gpu.export_engine()
    api, calls = local_driver_api(), []
    original = api.call
    def injected(name,*args):
        calls.append(name)
        if failure == 'instantiate' and name == 'cuGraphInstantiateWithFlags':
            raise RuntimeError('injected instantiation failure')
        return original(name,*args)
    monkeypatch.setattr(api,'call',injected)
    monkeypatch.setattr(module,'local_driver_api',lambda:api)
    if failure == 'occupancy':
        monkeypatch.setattr(cuda.cuda.driver,'occupancyMaxActiveBlocksPerMultiprocessor',lambda *args:0)
    with gpu.stream, pytest.raises((RuntimeError,ValueError)):
        ActorTurnGraph(gpu,chunk=128,threads=256)
    if failure == 'occupancy':
        assert 'cuGraphCreate' not in calls
    else:
        assert calls.count('cuGraphCreate') == calls.count('cuGraphDestroy') == 1
        assert 'cuGraphExecDestroy' not in calls
    assert not compare_states(gpu.export_engine(),before)['mismatches']
    assert gpu.kernels['prepare_consumption'].name == 'population_prepare_consumption'


def test_nonterminating_session_bound_fails_before_publication(native,cuda):
    gpu = ActorGraphBasketPopulation(network_engine(),max_attempts=2,actor_batch=4)
    folder = Path(__file__).resolve().parents[1]/'src/emergent_money/backend'
    source = (folder/'basket_session_kernel.cu').read_text()
    signature = re_session_signature(source)
    code = 'typedef unsigned long long Key;\n' + signature + '{ if(blockIdx.x==0 && threadIdx.x==0) { control[2]=0; control[4]=0; } }'
    gpu.session.kernel = cuda.RawKernel(code,'basket_session',enable_cooperative_groups=True)
    with pytest.raises(RuntimeError,match='stopped before completing'):
        gpu.run_actor_events(turns(range(4)),attempt_chunk=1)
    with gpu.stream:
        control = cuda.asnumpy(gpu._actor_graph.turn)
    assert control[2] == 2 and control[3] == 0 and control[5] == 3
    with pytest.raises(RuntimeError,match='re-import'):
        gpu.export_engine()
    gpu.close_graphs()


def re_session_signature(source):
    return next(m.group(0)[:-1] for m in KERNEL_SIGNATURE.finditer(source)
        if m.group(1) == 'basket_session')


def test_config_or_capacity_change_rejected_before_cycle_reset(native,cuda):
    gpu = ActorGraphBasketPopulation(network_engine())
    before = gpu.export_engine()
    config = gpu.config
    gpu.config = replace(config,price_hike=config.price_hike*2)
    with pytest.raises(ValueError,match='changed configuration'):
        gpu.step()
    gpu.config = config
    gpu.max_attempts = gpu.session._attempt_capacity+1
    with pytest.raises(ValueError,match='trace capacity'):
        gpu.step()
    assert not compare_states(gpu.export_engine(),before)['mismatches']


@pytest.mark.parametrize('goods,friends', [(3,4),(24,8),(100,100)])
@pytest.mark.parametrize('chunk,threads', [(1,64),(3,128),(128,256)])
@pytest.mark.parametrize('owner_type', [ActorGraphBasketPopulation,ScoreReuseBasketPopulation,
    GuardedScoreReuseBasketPopulation,ExactBudgetBasketPopulation,BreadthTableBasketPopulation,
    ObservationSumBasketPopulation,SkipConsumptionObservationPopulation,CombinedObservationSumPopulation,
    FusedObservationBasketPopulation,CommonUpdateGateBasketPopulation,AcceptedCommitBasketPopulation,
    LiveBoundsBasketPopulation,FrontierCertificateBasketPopulation,EmptyConsumptionBasketPopulation,
    FusedEmptyConsumptionBasketPopulation,ScreenedConsumptionBasketPopulation])
def test_every_attempt_of_both_sessions_matches_normal_native_verified_trace(native,cuda,monkeypatch,goods,friends,chunk,threads,owner_type):
    engine = network_engine(goods=goods,friends=friends)
    LegacyCycleRunner(engine)._reset_cycle_state()
    normal = ResidentBasketPopulation(clone(engine))
    original, traces = normal._run_session, {}
    def capture(actor,deal,*args,**kwargs):
        result = original(actor,deal,*args,**kwargs)
        control = cuda.asnumpy(normal.session.scratch['control'])
        traces[deal] = cuda.asnumpy(normal.session.scratch['trace'][:control[0]])
        return result
    monkeypatch.setattr(normal,'_run_session',capture)
    normal.run_actor_events(turns([0]),attempt_chunk=chunk,threads=threads)
    oracle = clone(engine)
    native.run_basket_agent_events(oracle,turns([0]))
    assert not compare_states(normal.export_engine(),oracle)['mismatches']
    gpu = owner_type(clone(engine))
    capacity = gpu.session._attempt_capacity
    buffers = {d:cuda.empty((capacity,10),cuda.float64) for d in (1,2)}
    counts = {d:cuda.empty(1,cuda.int32) for d in (1,2)}
    kernel = cuda.RawKernel('''
extern "C" __global__ void copy_trace(const double *trace, const int *control,
        double *output, int *count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i==0) *count=control[0];
    if(i<control[0]*10) output[i]=trace[i];
}''','copy_trace')
    session = ActorTurnGraph.session
    def audited(graph,deal):
        session(graph,deal)
        scratch = graph.owner.session.scratch
        graph.enqueue(kernel,(scratch['trace'],scratch['control'],buffers[deal],counts[deal]),
            (capacity*10+127)//128,128)
    monkeypatch.setattr(ActorTurnGraph,'session',audited)
    gpu.run_actor_events(turns([0]),attempt_chunk=chunk,threads=threads)
    for deal in (1,2):
        count = int(cuda.asnumpy(counts[deal])[0])
        np.testing.assert_array_equal(cuda.asnumpy(buffers[deal][:count]),traces[deal])
    traced = clone(engine)
    native.run_basket_agent_events(traced,[(0,0)])
    for deal in (2,1):
        trace = []
        native.run_phenomenon_session_stage(LegacyCycleRunner(traced),deal,
            np.array([0],np.int32),capacity,trace=trace)
        expected = np.asarray(trace,np.float64).reshape(-1,10)
        np.testing.assert_array_equal(traces[deal][:,:7],expected[:,:7])
        np.testing.assert_allclose(traces[deal][:,7:],expected[:,7:],rtol=2e-14,atol=0)
        if deal == 2:
            native.run_basket_agent_events(traced,[(0,2)])
    assert not compare_states(gpu.export_engine(),oracle)['mismatches']
    gpu.close_graphs()
