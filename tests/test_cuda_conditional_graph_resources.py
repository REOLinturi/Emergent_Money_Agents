import pytest

from emergent_money.cuda_conditional_graph_probe import CounterGraph, local_driver_api
from emergent_money.cuda_nested_conditional_probe import NestedCounterGraph
from emergent_money.basket_gpu_conditional_probe import ConditionalSession
from emergent_money.basket_gpu_session import capture_session
from test_basket_gpu_session import cuda, native, fixture_engine


@pytest.mark.parametrize('graph_type',[CounterGraph,NestedCounterGraph])
@pytest.mark.parametrize('blocks,threads',[(True,64),(0,64),(1,32),(1,64.),(1.5,64)])
def test_invalid_geometry_rejected_before_graph_creation(cuda,graph_type,blocks,threads):
    with pytest.raises(ValueError,match='dimensions'):
        graph_type(cuda,None,blocks=blocks,threads=threads)


@pytest.mark.parametrize('graph_type',[CounterGraph,NestedCounterGraph])
def test_compiled_occupancy_rejected_before_api_creation(cuda,graph_type,monkeypatch):
    api=local_driver_api()
    calls=[]
    original=api.call
    def record(name,*args):
        calls.append(name)
        return original(name,*args)
    monkeypatch.setattr(api,'call',record)
    blocks=cuda.cuda.runtime.getDeviceProperties(cuda.cuda.runtime.getDevice())['multiProcessorCount']*64
    with pytest.raises(ValueError,match='occupancy'):
        graph_type(cuda,api,blocks=blocks,threads=256)
    assert 'cuGraphCreate' not in calls


@pytest.mark.parametrize('graph_type',[CounterGraph,NestedCounterGraph])
def test_failed_instantiation_destroys_allocated_graph(cuda,graph_type,monkeypatch):
    api=local_driver_api()
    calls=[]
    original=api.call
    def inject(name,*args):
        calls.append(name)
        if name=='cuGraphInstantiateWithFlags':
            raise RuntimeError('injected instantiation failure')
        return original(name,*args)
    monkeypatch.setattr(api,'call',inject)
    with pytest.raises(RuntimeError,match='injected instantiation failure'):
        graph_type(cuda,api,blocks=2,threads=64)
    assert calls.count('cuGraphCreate')==calls.count('cuGraphDestroy')==1
    assert 'cuGraphExecDestroy' not in calls
    monkeypatch.setattr(api,'call',original)
    with CounterGraph(cuda,api,blocks=2,threads=64) as graph:
        state,_=graph.run(3)
        assert state[0]==3 and state[4]==0


def test_session_graph_cache_limit_closed_reuse_and_large_chunk(cuda,native):
    engine=fixture_engine()
    session=ConditionalSession(capture_session(engine,0,native,max_attempts=17),blocks=1)
    session.run(attempt_chunk=1)
    first=list(session._graphs.values())
    assert all(1<=int(cuda.asnumpy(graph.counter)[0])<=4 for graph in first)
    session.reset(capture_session(engine,0,native,deal_type=2,max_attempts=2))
    session.run(attempt_chunk=1)
    assert len(session._graphs)==2
    old=list(session._graphs.values())
    session.reset(capture_session(engine,0,native,max_attempts=2))
    session.run(attempt_chunk=512)
    assert len(session._graphs)==1 and all(graph.closed for graph in old)
    assert all(int(cuda.asnumpy(graph.counter)[0])==1 for graph in session._graphs.values())
    current=list(session._graphs.values())
    session.close_graphs()
    session.close_graphs()
    assert not session._graphs
    assert all(graph.closed and not graph.graph.value and not graph.executable.value for graph in current)
