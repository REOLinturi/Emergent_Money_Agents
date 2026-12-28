"""One-day stress test: keep the clocks and the validation boundary separate."""
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gpu_scale_turn as lab


@pytest.mark.parametrize('bad', [
    (10001,512,80), (0,512,80), (1010000,512,80), (10000,0,80),
    (10000,4097,80), (10000,512,31), (10000,512,161),
    (990000,4097,80), (1000000,8193,80),
])
def test_bounded_case(bad):
    with pytest.raises(ValueError,match='Unsafe shape'):
        lab.safety(*bad)


def test_extra_scratch_space_only_for_bounded_single_day():
    assert 0<lab.safety(1000000,4096,80)<lab.safety(1000000,8192,80)
    assert lab.safety(1000000,8192,80)==14_069_811_200


def test_no_shared_sellers_or_buyers_in_reference_even_for_one_way_edges():
    links=np.array([[1,2],[4,2],[5,0],[4,5],[2,3],[3,1]],np.int32)
    order=np.array([0,2,3,5,4,1],np.int32)
    batches=lab.distinct(links,order)
    assert sorted(np.concatenate(batches))==list(range(6))
    assert batches[0].tolist()==[0,3]
    for ids in batches:
        people=np.concatenate([ids,links[ids].ravel()])
        assert len(np.unique(people))==3*len(ids)


def test_first_difference_and_kernel_drift_fail_closed():
    x=np.arange(6,dtype=np.int32).reshape(2,3)
    lab.exact('ok',x,x.copy())
    for y in (x.ravel(),x.astype(np.int64)):
        with pytest.raises(ValueError):
            lab.exact('shape',x,y)
    y=x.copy()
    y[0,2]=y[1,1]=-1
    with pytest.raises(AssertionError) as err:
        lab.exact('mutation',x,y)
    assert err.value.args[1]==(0,2)
    for s in ('not found','start missing end','start start stop'):
        with pytest.raises(ValueError):
            lab.portion(s,'start','stop')


class Host(np.ndarray):
    def get(self):
        return np.asarray(self)


def test_trace_reassembles_actual_order_not_the_order_of_the_buyers():
    book=SimpleNamespace(idle=np.array([2,0,1]).view(Host))
    tape=np.zeros((3,2,13)).view(Host)
    clock=np.array([3]).view(Host)
    ticks=np.array([[1,2],[0,0],[0,0]],dtype=np.int32).view(Host)
    tape[0,:,1]=[101,102]
    tape[2,0,1]=100
    def collect():
        return lab.collect(np,book,np.arange(3),(tape,clock,ticks))
    rows=collect()
    assert rows[:,1].tolist()==[100,101,102]
    assert rows[:,13].tolist()==[2,0,0]
    ticks[2,0]=2
    with pytest.raises(AssertionError,match='tickets'):
        collect()
    ticks[2,0]=0
    tape[2,0,4]=100
    with pytest.raises(ValueError,match='Bad good'):
        collect()
    clock[0]=4
    with pytest.raises(ValueError,match='missing ticket'):
        collect()


def check_day(result):
    assert result['standard']==lab.g.KERNEL
    assert result['kernel']==lab.g.sha(lab.program().encode())
    oracle=lab.day.program(8,True,True)+'\n'+lab.ORDER.read_text(encoding='utf-8')
    assert result['oracle']==lab.g.sha(oracle.encode())
    for branch in ('independent','competition'):
        proof=result[branch]
        assert proof['checked']==lab.B
        assert proof['packets']==lab.B*182200
        assert 0<proof['early']==proof['incoming']<=proof['trades']
        assert 0<proof['unilateral']<lab.B*100
        assert proof['trades']==proof['consumption']+proof['inventory']
        assert (proof['stale']==0)==(branch=='independent')
    for row in result['rows']:
        assert row['unreturned']==result['independent']['unilateral']*row['copies']
        assert row['n']==lab.B*row['copies']
        assert 0<row['maximum']<=row['width']
        assert row['allocated']<lab.safety(row['n'],row['width'],result['slots'])
        assert len(row['repeats'])==3
        assert row['seconds']==median(r['seconds'] for r in row['repeats'])
        for r in row['repeats']:
            assert 0<r['peak']<10000 and r['seconds']>0
            assert 0<r['incoming']<=row['n']*result['slots']
            assert r['trades']==r['consumption']+r['inventory']
            assert 0<r['stale']<=r['attempts']-r['trades']


@pytest.mark.parametrize('key',['middle1500','final3000'])
def test_report_rechecks_source_phase_counts_and_identical_calendar(key):
    root=Path(__file__).resolve().parents[1]/'experiment_results'
    def read(name):
        return json.loads((root/f'gpu_scale_{name}_{key}.json').read_text('utf-8'))
    result=read('turn')
    earlier=read('pass')
    for field in ('archive','day','seed','simulation_seed'):
        assert earlier[field]==result[field]
    check_day(result)
    prior={(r['n'],r['width']):r for r in earlier['rows']}
    assert len(result['rows'])==len(prior)==6
    for row in result['rows']:
        src=prior.pop((row['n'],row['width']))
        for field in ('copies','order','sizes','groups','shared','links','back','unreturned','maximum'):
            assert row[field]==src[field]
    assert not prior


def test_workload_extremes_use_one_lift_per_population_and_reverse_width_order():
    root=Path(__file__).resolve().parents[1]/'experiment_results'
    visits=[]
    for label, seed, day, widths in [('quiet2164',2164,2000,[512,4096]), ('busy2165',2165,500,[4096,512])]:
        result=lab.g.load(root/f'gpu_scale_turn_{label}.json')
        check_day(result)
        assert (result['simulation_seed'],result['day'])==(seed,day)
        lab.g.token(result['archive'])
        assert result['seed']==2281 and result['slots']==80 and result['priority']==64
        rows=result['rows']
        assert [r['copies'] for r in rows]==[10,100,100,10]
        assert [r['width'] for r in rows]==[w for w in widths for _ in range(2)]
        for a,b in ((rows[0],rows[3]),(rows[1],rows[2])):
            for field in ('links','back','unreturned','n'):
                assert a[field]==b[field]
        visits.append(result)
    quiet,busy=visits
    assert quiet['archive']!=busy['archive']
    assert quiet['competition']['trades']<busy['competition']['trades']
    for field in ('script','gpu','standard','kernel','oracle','seed'):
        assert quiet[field]==busy[field]


@pytest.mark.parametrize('day,trial',[('middle1500','wide'), ('final3000','wide'), ('final3000','repeat')])
def test_extended_widths_have_same_history_and_4096_control(day,trial):
    root=Path(__file__).resolve().parents[1]/'experiment_results'
    def read(prefix=''):
        return json.loads((root/f'gpu_scale_turn_{prefix}{day}.json').read_text('utf-8'))
    short, wide = read(), read(trial+'_')
    for k in ('standard','simulation_seed','seed','day','archive','kernel','oracle','independent','slots'):
        assert short[k] == wide[k]
    control=next(r for r in short['rows'] if r['n']==1000000 and r['width']==4096)
    if trial=='repeat':
        earlier={r['width']:r for r in read('wide_')['rows']}
    assert sorted(x['width'] for x in wide['rows'])==[4096,5120,6144,8192]
    assert wide['competition']['packets']==1822000000
    for row in wide['rows']:
        for field in ('n','links','back','unreturned'):
            assert row[field]==control[field]
        if row['width']==4096 or trial=='repeat':
            target=earlier[row['width']] if trial=='repeat' else control
            for field in ('sizes','order','groups','shared'):
                assert row[field]==target[field]
        assert row['maximum']==row['width']
        assert row['allocated']<lab.safety(row['n'],row['width'],wide['slots'])
        assert len(row['repeats'])==3
        assert row['seconds']==median(x['seconds'] for x in row['repeats'])
        for r in row['repeats']:
            assert r['trades']==r['consumption']+r['inventory']
            assert r['attempts']>=r['trades']+r['stale']
            assert 0<r['peak']<10000 and 0<r['incoming']<=row['n']*wide['slots']
