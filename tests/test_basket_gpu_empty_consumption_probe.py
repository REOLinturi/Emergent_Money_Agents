from pathlib import Path

import numpy as np
import pytest

from emergent_money.basket_gpu_empty_consumption_probe import (
    GUARD_SOURCE,EmptyConsumptionAuditPopulation,FusedEmptyConsumptionAuditPopulation,
    ScreenedConsumptionAuditPopulation,empty_consumption_score_source,fused_quote_guard_source)
from emergent_money.basket_gpu_population import ResidentBasketPopulation
from emergent_money.agent_wave_probe import COUNTERS,compare_states
from test_basket_gpu_session import cuda,native
from test_basket_gpu_population import network_engine,clone
from test_basket_gpu_actor_graph_probe import turns


def scorer_source():
    return (Path(__file__).resolve().parents[1]/'src/emergent_money/backend/wave_score_kernel.cu').read_text()


def test_only_guard_added_to_original_score_arithmetic():
    original=scorer_source()
    code=empty_consumption_score_source(original)
    start='    const int slot = local / goods;'
    stop='// Ordered after the exhaustive scorer'
    assert code[code.index(start):code.index(stop)]==original[original.index(start):original.index(stop)]
    with pytest.raises(ValueError,match='scorer anchor'):
        empty_consumption_score_source(original.replace(start,''))


@pytest.mark.parametrize('goods,friends',[(3,4),(24,8),(100,100)])
@pytest.mark.parametrize('threads',[64,128,256])
@pytest.mark.parametrize('screen_offers',[False,True])
def test_all_kept_scores_identical_and_numeric_guard_falls_back(cuda,goods,friends,threads,screen_offers):
    rng=np.random.default_rng(2021)
    packed=rng.uniform(.2,4.,(3+5*friends)*goods).astype(np.float32)
    local=np.zeros(17*(friends+1)*goods,np.float32)
    local[(friends+1)*goods:(friends+1)*goods+goods]=np.arange(goods)%3
    shape=(goods,friends*goods)
    normal=cuda.RawKernel(scorer_source(),'wave_score_keys',options=('--fmad=false','--ftz=false','--prec-div=true'))
    trial=cuda.RawKernel(empty_consumption_score_source(scorer_source(),audit=True,screen_offers=screen_offers),'consumption_score_keys',
        options=('--fmad=false','--ftz=false','--prec-div=true'))
    guards=cuda.RawModule(code=GUARD_SOURCE,options=('--std=c++17',))
    turn=cuda.asarray([0,1,0,0,0,0],dtype=cuda.int32)
    state=cuda.asarray(local)
    offers=(np.arange(goods)%2).astype(np.uint8)
    offer_device=cuda.asarray(offers)
    need=local[(friends+1)*goods:(friends+1)*goods+goods]
    for mode in ('safe','edge','safe-stage-overflow','safe-zero-role','above','nan','overflow'):
        inputs=packed.copy()
        if mode=='edge':inputs[0]=np.float32(2**32)
        elif mode=='above':inputs[0]=np.nextafter(np.float32(2**32),np.float32(np.inf))
        elif mode=='nan':inputs[0]=np.nan
        elif mode=='overflow':inputs[:]=np.finfo(np.float32).max
        elif mode in ('safe-stage-overflow','safe-zero-role'):
            inputs[:]=np.float32(2**32)
            inputs[:goods]=0.
            for slot in range(friends):
                peer=(3+5*slot)*goods
                inputs[peer+goods:peer+2*goods]=np.float32(1e-6)
            if mode=='safe-zero-role':inputs[2*goods:3*goods]=0.
        quotes=cuda.asarray(inputs)
        expected,actual=cuda.empty(shape,cuda.uint64),cuda.empty(shape,cuda.uint64)
        flag,baseline=cuda.zeros(1,cuda.uint32),cuda.zeros(1,cuda.uint32)
        unsafe=cuda.ones(1,cuda.uint32)
        counts=cuda.zeros(5 if screen_offers else 3,cuda.uint64)
        guards.get_function('clear_consumption_guard')((1,),(1,),(unsafe,flag,turn))
        guards.get_function('check_consumption_quotes')(((len(inputs)+threads-1)//threads,),(threads,),
            (quotes,unsafe,turn,np.int32(len(inputs))))
        args=(quotes,expected,baseline,np.int32(goods),np.int32(friends),np.int64(0),np.int64(goods))
        grid=((expected.size+threads-1)//threads,)
        normal(grid,(threads,),args)
        extra=(offer_device,) if screen_offers else ()
        trial(grid,(threads,),(quotes,actual,flag,*args[3:],turn,state,unsafe,*extra,counts))
        old,new=cuda.asnumpy(expected),cuda.asnumpy(actual)
        checked=mode in ('above','nan','overflow')
        assert bool(cuda.asnumpy(unsafe)[0])==checked
        if checked:np.testing.assert_array_equal(new,old)
        else:
            expected_keys=old.copy()
            expected_keys[need<1]=np.uint64(2**64-1)
            if screen_offers:expected_keys[:,np.tile(offers==0,friends)]=np.uint64(2**64-1)
            np.testing.assert_array_equal(new,expected_keys)
        np.testing.assert_array_equal(cuda.asnumpy(flag),cuda.asnumpy(baseline))
        expected_counts=[goods,0 if checked else int((need<1).sum()),goods if checked else 0]
        if screen_offers:
            omitted=0 if checked else int((need<1).sum()*goods+(need>=1).sum()*(offers==0).sum())*friends
            expected_counts += [goods*goods*friends,omitted]
        assert cuda.asnumpy(counts).tolist()==expected_counts


@pytest.mark.parametrize('owner_type',[EmptyConsumptionAuditPopulation,FusedEmptyConsumptionAuditPopulation,ScreenedConsumptionAuditPopulation])
def test_readonly_audit_and_all_fallback_failures_preserve_publication(native,cuda,owner_type):
    engine=network_engine(goods=24,friends=30)
    owner=owner_type(clone(engine),actor_batch=4)
    normal=ResidentBasketPopulation(clone(engine))
    events=turns(range(4))
    owner.run_actor_events(events);normal.run_actor_events(events)
    actual,expected=owner.export_engine(),normal.export_engine()
    assert not compare_states(actual,expected)['mismatches']
    assert all(getattr(actual,n)==getattr(expected,n) for n in COUNTERS)
    with owner.stream:counts=cuda.asnumpy(owner._actor_graph.consumption_counts)
    assert counts[0]==4*24 and counts[1]<=counts[0] and counts[2]<=counts[0]
    owner.close_graphs()


def test_fused_guard_fail_closed_and_preserves_other_population_functions():
    source=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_population_kernel.cu').read_text()
    code,_=fused_quote_guard_source(source)
    from emergent_money.basket_gpu_actor_graph_probe import device_index_source
    normal,_=device_index_source(source)
    start='extern "C" __global__ void population_scatter('
    assert code[code.index(start):]==normal[normal.index(start):]
    assert code.count('atomicOr(unsafe,1u);')==2
    with pytest.raises(ValueError,match='gather guard anchor'):
        fused_quote_guard_source(source.replace('const long long ng = (long long)N * G,','const long long ng = N * G,'))


@pytest.mark.parametrize('threads',[64,128,256])
def test_fused_guard_observes_actual_own_peer_and_tce_quotes(cuda,threads):
    source=(Path(__file__).resolve().parents[1]/'src/emergent_money/backend/basket_population_kernel.cu').read_text()
    code,_=fused_quote_guard_source(source)
    normal=cuda.RawModule(code=source,options=('--fmad=false','--ftz=false','--prec-div=true'))
    fused=cuda.RawModule(code=code,options=('--fmad=false','--ftz=false','--prec-div=true'))
    n,g,f=4,3,2
    ids=cuda.asarray([[1,2],[0,3],[0,3],[1,2]],dtype=cuda.int32)
    roles=cuda.ones((n,g),cuda.int32)
    reciprocal=cuda.asarray([0,0],dtype=cuda.int32)
    standards=cuda.zeros(g,cuda.float32)
    turn=cuda.asarray([0,1,0,0,0,0],dtype=cuda.int32)
    cells=(3+5*f)*g
    for location,value in [('own',1.),('own',float(2**32)),('own',np.nan),
            ('peer',np.inf),('peer',float(np.finfo(np.float32).max)),('tce',np.nan),
            ('tce',float(2**33)),('missing',np.nan)]:
        core=np.ones((17,n,g),np.float32)
        transparency=np.ones((n,f,g),np.float32)
        if location=='own':core[5,0,0]=value
        elif location in ('peer','missing'):core[5,1,0]=value
        else:transparency[0,0,0]=value
        contacts=ids.copy()
        if location=='missing':contacts[0,0]=-1
        shared=(cuda.asarray(core),roles,contacts,cuda.asarray(transparency),standards,reciprocal)
        expected,actual=cuda.empty(cells,cuda.float32),cuda.empty(cells,cuda.float32)
        unsafe=cuda.zeros(1,cuda.uint32)
        dims=(np.int32(n),np.int32(g),np.int32(f))
        grid=((cells+threads-1)//threads,)
        normal.get_function('population_quotes')(grid,(threads,),(*shared,expected,*dims,np.int32(0),np.float32(.5)))
        fused.get_function('population_quotes')(grid,(threads,),(*shared,actual,*dims,turn,np.float32(.5),unsafe))
        old,new=cuda.asnumpy(expected),cuda.asnumpy(actual)
        np.testing.assert_array_equal(new.view(np.uint32),old.view(np.uint32))
        assert bool(cuda.asnumpy(unsafe)[0])==bool(np.any(~np.isfinite(old)) or np.any(np.abs(old)>2**32))
