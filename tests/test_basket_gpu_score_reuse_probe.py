from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emergent_money.agent_wave_probe import COUNTERS, compare_states
from emergent_money.basket_gpu_actor_graph_probe import (ActorGraphBasketPopulation, ActorTurnGraph,
    KERNEL_SIGNATURE, device_index_source)
from emergent_money.basket_gpu_score_reuse_probe import (ScoreReuseBasketPopulation,
    GuardedScoreReuseBasketPopulation, GUARDED_PRELUDE, guarded_score_source)
from emergent_money.legacy_cycle import LegacyCycleRunner
from test_basket_gpu_actor_graph_probe import turns
from test_basket_gpu_population import clone, network_engine
from test_basket_gpu_session import cuda, native, fixture_engine


@pytest.fixture(params=[ScoreReuseBasketPopulation,GuardedScoreReuseBasketPopulation])
def owner_type(request):
    return request.param


def test_guarded_scorer_body_is_literal_original_arithmetic():
    source = (Path(__file__).resolve().parents[1]/'src/emergent_money/backend/wave_score_kernel.cu').read_text()
    ordinary,_ = device_index_source(source,actor_required=False)
    guarded = guarded_score_source(source)
    assert KERNEL_SIGNATURE.sub('',guarded).replace(GUARDED_PRELUDE,'') == KERNEL_SIGNATURE.sub('',ordinary)


@pytest.mark.parametrize('goods,friends', [(3,4),(24,8),(100,30),(100,100),(129,8)])
@pytest.mark.parametrize('batch', [1,4,8])
@pytest.mark.parametrize('chunk,threads', [(1,64),(3,128),(128,256)])
def test_reuse_matches_rust_across_serial_repeated_and_nonconsecutive_actors(
        native,cuda,goods,friends,batch,chunk,threads,owner_type):
    engine = network_engine(goods=goods,friends=friends)
    engine.cycle = 501
    LegacyCycleRunner(engine)._reset_cycle_state()
    gpu = owner_type(engine,actor_batch=batch)
    oracle = clone(engine)
    events = turns([0,1,2,3,4,5,0,2,1])
    native.run_basket_agent_events(oracle,events)
    gpu.run_actor_events(events,attempt_chunk=chunk,threads=threads)
    actual = gpu.export_engine()
    assert not compare_states(actual,oracle)['mismatches']
    assert all(getattr(actual,n) == getattr(oracle,n) for n in COUNTERS)
    with gpu.stream:
        counts = cuda.asnumpy(gpu._actor_graph.score_counts)
    np.testing.assert_array_equal(counts,[9,0,9])
    gpu.close_graphs()


@pytest.mark.parametrize('strength', [0.,.5])
@pytest.mark.parametrize('pairwise', [False,True])
def test_reuse_three_cycles_reset_dynamic_caches_reports_and_history(native,cuda,strength,owner_type,pairwise):
    engine = fixture_engine(goods=9,friends=4,pairwise=pairwise)
    engine.config = replace(engine.config,experimental_endogenous_standardization_strength=strength,
        experimental_transparency_learning_mode='recent-count',experimental_storage_class_mode='mod3')
    engine.state.friend_sold[:,::2] = np.nextafter(np.float32(0),np.float32(1))
    gpu = owner_type(engine,actor_batch=8)
    graph = None
    for i in range(3):
        a,b = gpu.step(),engine.step()
        actual = gpu.export_engine()
        assert a == b and actual.history == engine.history and actual.cycle == engine.cycle
        assert not compare_states(actual,engine)['mismatches']
        assert all(getattr(actual,n) == getattr(engine,n) for n in COUNTERS)
        if graph is not None:
            assert graph is gpu._actor_graph
        graph = gpu._actor_graph
        with gpu.stream:
            counts = cuda.asnumpy(graph.score_counts)
        np.testing.assert_array_equal(counts,[(i+1)*gpu.population,0,(i+1)*gpu.population])
    gpu.close_graphs()


@pytest.mark.parametrize('change', ['own-price','friend-price','role','transparency','inventory','friend-id','nan'])
def test_changed_live_inputs_rescore_or_hit_without_stale_dynamic_state(native,cuda,monkeypatch,change,owner_type):
    engine = network_engine(goods=9,friends=4)
    replacement = next(i for i in range(1,engine.config.population) if i not in engine.state.friend_id[0])
    if change == 'friend-id':
        s = engine.state
        peer = s.friend_id[0,0]
        for name in ('purchase_price','sales_price','role'):
            value = getattr(s,name)
            value[1:] = value[peer].copy()
        s.transparency.fill(engine.config.initial_transparency)
    LegacyCycleRunner(engine)._reset_cycle_state()
    owner_types = (ActorGraphBasketPopulation,owner_type)
    mutations = {
        'own-price': 'core[4*ng+row]*=2.f;',
        'friend-price': 'core[5*ng+(long long)peer*G]*=2.f;',
        'role': 'roles[row]=roles[row]==12?10:12;',
        'transparency': 'transparency[(long long)actor*F*G]*=.5f;',
        'inventory': 'core[row]+=11.f;',
        'friend-id': f'ids[actor*F]={replacement};',
        'nan': 'core[5*ng+row]=__uint_as_float(0x7fc00000u);',
    }
    kernel = cuda.RawKernel('''
extern "C" __global__ void inject(float *core, int *roles, float *transparency,
        int *ids, const int *turn, int N, int G, int F) {
    if(turn[2]) return;
    int actor=turn[0],peer=ids[actor*F];
    long long ng=(long long)N*G,row=(long long)actor*G;
    '''+mutations[change]+'\n}','inject')
    original = ActorTurnGraph.record_stage
    def inject(graph,name):
        original(graph,name)
        if name == 'advance_surplus':
            o = graph.owner
            graph.enqueue(kernel,(o.core,o.state.role,o.state.transparency,o.state.friend_id,
                graph.turn,np.int32(o.population),np.int32(o.goods),np.int32(o.friends)),1,1)
    monkeypatch.setattr(ActorTurnGraph,'record_stage',inject)
    owners = [t(clone(engine)) for t in owner_types]
    for owner in owners:
        if change == 'nan':
            with pytest.raises(FloatingPointError,match='NaN score'):
                owner.run_actor_events(turns([0,1]))
            with owner.stream:
                status = cuda.asnumpy(owner._actor_graph.turn)
                assert status[2] == 1 and status[3] == 0
            with pytest.raises(RuntimeError,match='re-import'):
                owner.export_engine()
        else:
            owner.run_actor_events(turns([0]))
    with owners[1].stream:
        counts = cuda.asnumpy(owners[1]._actor_graph.score_counts)
    hit = change in ('inventory','friend-id')
    np.testing.assert_array_equal(counts,[1,int(not hit),int(hit)])
    if change != 'nan':
        a,b = [o.export_engine() for o in owners]
        assert not compare_states(a,b)['mismatches']
        assert all(getattr(a,n) == getattr(b,n) for n in COUNTERS)
        oracle = clone(engine)
        native.run_basket_agent_events(oracle,[(0,p) for p in range(3)])
        s = oracle.state
        if change == 'own-price': s.purchase_price[0,0] *= np.float32(2)
        if change == 'friend-price': s.sales_price[s.friend_id[0,0],0] *= np.float32(2)
        if change == 'role': s.role[0,0] = 10 if s.role[0,0] == 12 else 12
        if change == 'transparency': s.transparency[0,0,0] *= np.float32(.5)
        if change == 'inventory': s.stock[0,0] += np.float32(11)
        if change == 'friend-id': s.friend_id[0,0] = replacement
        native.run_basket_agent_events(oracle,[(0,3),(0,4)])
        assert not compare_states(b,oracle)['mismatches']
        assert all(getattr(b,n) == getattr(oracle,n) for n in COUNTERS)
    else:
        with owners[1].stream:
            np.testing.assert_array_equal(cuda.asnumpy(owners[0].core),cuda.asnumpy(owners[1].core))
    for owner in owners: owner.close_graphs()


@pytest.mark.parametrize('bits', [0x80000000,0x00000001,0x3f800000,0x7fc00001])
def test_bit_comparison_covers_every_quote_cell_without_tolerance(native,cuda,bits,owner_type):
    gpu = owner_type(network_engine(goods=9,friends=4))
    gpu.run_actor_events(turns([0]))
    graph = gpu._actor_graph
    with gpu.stream:
        packed = cuda.zeros_like(graph.saved_quotes)
        graph.saved_quotes.fill(0)
        expected = np.zeros(packed.size,np.uint32)
        for i in range(packed.size):
            expected[i] = bits
            packed.view(cuda.uint32).set(expected)
            graph.quote_changed.fill(0)
            graph.reuse_kernels['compare_quotes'](((packed.size+255)//256,),(256,),
                (packed,graph.saved_quotes,graph.quote_changed,graph.turn,np.int32(packed.size)))
            assert int(cuda.asnumpy(graph.quote_changed)[0]) == 1
            expected[i] = 0
    gpu.close_graphs()


def test_actor_metadata_never_allows_cross_actor_or_unvalidated_reuse(native,cuda,owner_type):
    gpu = owner_type(network_engine())
    gpu.run_actor_events(turns([0]))
    graph = gpu._actor_graph
    with gpu.stream:
        for metadata,wanted in [([graph.turn.get()[0],1],0),([-1,1],1),([0,0],1)]:
            graph.quote_metadata.set(np.array(metadata,np.int32))
            graph.reuse_kernels['reset_comparison']((1,),(1,),
                (graph.quote_changed,graph.quote_metadata,graph.turn,gpu.session.search._invalid))
            assert int(cuda.asnumpy(graph.quote_changed)[0]) == wanted
    gpu.close_graphs()


@pytest.mark.parametrize('cause', ['other-actor','unvalidated'])
def test_cache_identity_miss_rebuilds_complete_scores(native,cuda,monkeypatch,owner_type,cause):
    engine = network_engine()
    oracle = clone(engine)
    events = turns([0])
    native.run_basket_agent_events(oracle,events)
    kernel = cuda.RawKernel('''
extern "C" __global__ void invalidate(int *metadata, int cause) {
    if (cause) metadata[1]=0; else metadata[0]=-1;
}''','invalidate')
    # Place the injected miss BEFORE comparison, not after the decision to hit.
    prepare = owner_type.graph_type.enqueue_scores
    def inject(graph,packed,deal):
        if deal == 1:
            graph.enqueue(kernel,(graph.quote_metadata,np.int32(cause=='unvalidated')),1,1)
        return prepare(graph,packed,deal)
    monkeypatch.setattr(owner_type.graph_type,'enqueue_scores',inject)
    gpu = owner_type(engine)
    gpu.run_actor_events(events)
    actual = gpu.export_engine()
    assert not compare_states(actual,oracle)['mismatches']
    assert all(getattr(actual,n) == getattr(oracle,n) for n in COUNTERS)
    with gpu.stream:
        np.testing.assert_array_equal(cuda.asnumpy(gpu._actor_graph.score_counts),[1,1,0])
    gpu.close_graphs()


def test_first_session_nan_cannot_validate_or_publish_cache(native,cuda,owner_type):
    gpu = owner_type(network_engine(),actor_batch=8)
    with gpu.stream:
        gpu.state.sales_price[0,:] = np.nan
    with pytest.raises(FloatingPointError,match='NaN score'):
        gpu.run_actor_events(turns(range(4)))
    with gpu.stream:
        np.testing.assert_array_equal(cuda.asnumpy(gpu._actor_graph.score_counts),[1,0,0])
        assert cuda.asnumpy(gpu._actor_graph.quote_metadata)[1] == 0
        status = cuda.asnumpy(gpu._actor_graph.turn)
        assert status[2] == 1 and status[3] == 0
    with pytest.raises(RuntimeError,match='re-import'):
        gpu.export_engine()
    gpu.close_graphs()
