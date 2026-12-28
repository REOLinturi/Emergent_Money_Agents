"""Audit compact G60 window experiments on a machine without a GPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import gpu_cash_tickets as ticket, gpu_route_tiles as rt
from scripts import gpu_calendar_dag as dag, gpu_packet_probe as packet
from scripts import gpu_route_live as live, gpu_route_load as load
from scripts.parallel_lab import money_flow as money, day


DATA = Path(__file__).resolve().parents[1]/'experiment_results'


def read(name):
    return json.loads((DATA/('gpu_route_'+name+'.json')).read_bytes())


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


SOURCE = money.SOURCE.read_text(encoding='utf-8')
LEDGER = sha(SOURCE+'\n'+rt.SRC.read_text(encoding='utf-8'))


def test_reversal_later_than_sale():
    first = [(1,7,131079,99,0,4.,1.,.5,.5)]
    last = [(1,131079,7,99,0,2.,1.,1.,.5)]
    both, _ = rt.slow_ledger([first,[],last])
    for part in (first,last):
        alone, _ = rt.slow_ledger([part])
        assert all(not x[6:].any() for x in alone.values())
    # Sender pays four gross in the return leg. Only two reach person 7.
    assert both[131079][0,0]==4 and both[131079][4,0]==2
    assert both[7][3,0]==2
    assert tuple(both[7][6:,0]) == (2.,2.)
    assert tuple(both[7][6:,99]) == (2.,2.)
    assert both[7][4,0] == 4.
    assert both[131079][5,99] == 4.
    direct, _ = rt.slow_ledger([[(0,7,999999,0,99,4.,1.,.75,.5)]])
    assert direct[7][2,0]==0 and direct[999999][3,99]==4


def test_streamed_ledger_capture():
    data = read('tiles_stream20_3000')
    assert data['recorder']==LEDGER and data['kernel']==live.BASE
    assert data['observer']==sha(SOURCE) and data['controls']['highest']==999999
    arm, = data['comparisons']
    assert arm['method']=='stream' and arm['capture_bytes']==64*data['chunk']
    assert arm['sides']==[data['settled'][-1]]*2
    assert arm['used']==data['occupied'] and arm['visits']>=data['settled'][-1]
    assert set(arm['route_error'])==set(rt.ROUTES) and set(arm['ledger_error'])==set(rt.LEDGER)
    assert all(0<=v[1]<=1 for v in [*arm['route_error'].values(),*arm['ledger_error'].values()])


def test_peer_and_good_are_not_the_same_key():
    # 131072+good used to designate a countergood, not a person.
    rows = [(1,7,131079,14,0,5.,1.,1.,1.), (1,7,999999,0,7,2.,1.,1.,1.)]
    ledger, _ = rt.slow_ledger([rows])
    assert ledger[7][6:,0].sum()==0
    positions, keys = rt.slow_ledger(rt.fixture())
    assert keys==42 and set(positions)=={7,131079,131072,131071,999999}


@pytest.mark.parametrize('count',[1,2,3,7,40,101])
def test_pair_intervals(count):
    visited = Counter()
    for tile in range(count):
        bucket = [i for start,end in rt.pairs(tile,count) for i in range(start,end)]
        expected = [max(j,tile)*(max(j,tile)+1)//2+min(j,tile) for j in range(count)]
        assert bucket==expected
        visited.update(bucket)
    assert set(visited)==set(range(count*(count+1)//2))
    assert Counter(visited.values())==Counter({1:count,2:count*(count-1)//2})


def test_limit_and_mismatch():
    assert rt.shape(1_000_000,2048,1)['tiles']==489
    for dims in [(0,1,1),(1_000_001,1,1),(20_000,0,1),(10,20,1),(150,150,2**31)]:
        with pytest.raises(ValueError):
            rt.shape(*dims)
    for wrong in [np.array([np.nan]),np.array([np.inf]),np.array([-1.]),np.empty((1,1))]:
        with pytest.raises(ValueError):
            rt.equality('position',wrong,np.ones(1))
    with pytest.raises(AssertionError):
        rt.equality('position',np.array([1.01]),np.ones(1))


def test_nothing_but_recording_changed():
    src = day.program(8,True,True)
    assert sha(src)==live.BASE
    bare = ticket.emitter()
    for extra in (ticket.EXTRA,ticket.RECORD,ticket.SHAPE):
        assert bare.count(extra)==1
        bare = bare.replace(extra,'')
    assert bare==src
    assert ticket.emitter().index('forbid=claim(')<ticket.emitter().index(ticket.RECORD)
    assert 'tried>=limit' in bare
    with pytest.raises(ValueError):
        live.daily_only(SOURCE+' ')
    for daily in (live.daily_only(SOURCE),ticket.consume()):
        assert 'atomicAdd(ledger+' not in daily
        assert 'bank.leg(' not in daily
        assert 'atomicAdd(out+LEG_LOSS' in daily
        assert 'last' in daily and 'OTHER_THREE' in daily
    with pytest.raises(ValueError):
        ticket.replace_once('xxx','x','y')


def check_window(window,n,start=3000):
    assert window['settled']==sum(row['trades'] for row in window['days'])>0
    assert [row['cycle'] for row in window['days']]==list(range(start+1,start+11))
    assert window['elapsed']>window['through_days']>0
    assert window['issued']>=window['medium']>0
    if window['arm']=='full':
        return
    assert window['sides']==[window['settled']]*2
    assert window['settled']<=window['calls']<=2*window['settled']
    assert 0<window['peak']<=window['used']
    assert 0<window['close']<window['elapsed']
    assert 0<window['offload']<window['through_days']
    if window['arm']!='check':
        assert window['errors'] is None
        return
    err = window['errors']
    assert len(err['daily'])==48
    assert set(err['routes'])==set(rt.ROUTES)
    for absolute,normalized in [*err['daily'].values(),*err['routes'].values(),err['positions']]:
        assert 0<=normalized<=1 and 0<=absolute<1
    assert n in (10000,20000)


@pytest.mark.parametrize('name',['10a','20a','ticket10','ticket20'])
def test_live_windows(name):
    data = read('live_'+name)
    assert data['recorder']==LEDGER
    assert data['kernel']==live.BASE and data['observer']==sha(SOURCE)
    assert data['source']==sha(live.daily_only(SOURCE))
    assert data['checks']['overflow_rejected'] and data['checks']['narrowing_rejected']
    assert data['checks']['highest']==999999
    ticketed = name.startswith('ticket')
    schedules = set()
    for entry in data['windows']:
        check_window(entry,data['n'],data['through'])
        schedules.add(entry['days'][0]['schedule'])
        if entry['arm']!='full':
            assert entry['high_water']<data['chunk']
            if ticketed:
                assert entry['emitter']==sha(ticket.emitter()) and entry['reader']==sha(ticket.consume())
    assert len(schedules)==1
    assert data['windows'][0]['arm']=='check'
    if len(data['windows'])>1:
        assert [x['arm'] for x in data['windows'][1:]]==['full','host','host','full']
        assert data['windows'][1]['device_observer']>data['windows'][2]['device_observer']


@pytest.mark.parametrize('name',['40a','100a','ticket100','joint100'])
def test_stress_fixture(name):
    data = read('load_'+name)
    joint = name=='joint100'
    ticketed = name.startswith('ticket') or joint
    master = 'ticket20' if ticketed else '20a'
    path = DATA/f'gpu_route_live_{master}.json'
    assert data['recorder']==LEDGER
    assert data['source']==sha(live.daily_only(SOURCE))
    assert data['kernel']==live.BASE and data['observer']==sha(SOURCE)
    # The two published baselines were written by Windows text-mode IO.
    assert data['validation']==sha(path.read_text(encoding='utf-8').replace('\n','\r\n'))
    meta = dict(config=dict(population=20_000,active_acquaintances=100,acquaintances=100),
                pages=8,cycle=data['through'],width=512,sha256=data['checkpoint'])
    emit = (None,None,sha(ticket.emitter()),sha(ticket.consume()))
    load.checked(meta,path,LEDGER,data['source'],emit if ticketed else None)
    with pytest.raises(ValueError):
        load.checked(meta,path,LEDGER,data['source'],None if ticketed else emit)
    assert data['n']==20000*data['copies']<=100000
    windows = data['windows']
    if joint:
        assert data['calendar']==dag.kernel_digest()
        assert data['audit']['calendars']==10 and data['audit']['checked']==[200000]*2
        assert data['audit']['emitter']==emit[2] and data['audit']['reader']==emit[3]
        check_window(data['audit'],20000,data['through'])
        assert [r['width'] for r in windows]==[2048]*4
        assert [r['trial'] for r in windows]==['original','joint','joint','original']
        assert len({r['days'][0]['schedule'] for r in windows})==1
        for r in windows+[data['audit']]:
            assert r['packet']==sha(packet.variant(day.program(8,True,True),r['trial']))
            assert r['reuse']==rt.shape(20000,1000,1)['ledger']
    else:
        assert [r['width'] for r in windows]==([512] if name=='100a' else [512,2048,2048,512])
    for w in windows:
        check_window(w,data['n'],data['through'])
        assert w['arm']=='host'
        assert w['fixture']==windows[0]['fixture']
        assert w['fixture']['copies']==data['copies']
        assert w['high_water']<data['chunk']
        if ticketed:
            assert w['emitter']==emit[2] and w['reader']==emit[3]
        assert w['reserved']==load.reservation(meta,w['free'],data['copies'],w['width'],
                                              data['tile'],data['chunk'],tickets=ticketed,joint=joint)
        for d in w['days']:
            assert d['contacts']==100 and d['groups']*w['width']>=data['n']
            assert 0<d['pool_used']<=d['pool_allocated']<w['free']
            assert d['stale']>=0
    with pytest.raises(MemoryError):
        load.reservation(meta,1,data['copies'],512,data['tile'],data['chunk'])
    with pytest.raises(ValueError):
        load.reservation(meta,10**11,data['copies'],512,1000,524288,tickets=True,joint=True)
