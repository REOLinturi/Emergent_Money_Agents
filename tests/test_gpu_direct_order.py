"""The offline order probe never forms a priority or new price for an agent."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import gpu_direct_order as probe, gpu_direct_report as report, gpu_exchange as g


def test_cannot_co_serve_even_one_way():
    links=np.array([[2],[0],[3],[0]],np.int32)
    assert np.array_equal(probe.first(np.array([1,2]),links),[2,0,1,3])
    for people in ([0,1],[1,0],[0,2],[3,2],[1,1]):
        with pytest.raises(ValueError):
            probe.first(np.array(people),links)


def test_same_sellers_remain_distinct_from_direct_contacts():
    links=np.array([[4,5],[5,4],[4,6],[6,7]],np.int32)
    assert probe.independent(links,np.arange(4),2).tolist()==[0,3]
    with pytest.raises(ValueError,match='independent'):
        probe.independent(links,np.arange(4),3)


def test_common_order_and_groups_even_if_slots_have_been_sorted(monkeypatch):
    x=np.arange(100,dtype=np.int32)
    def batches(_,seed,width):
        perm=np.random.default_rng(seed).permutation(x)
        return [np.sort(perm[i:i+width]) for i in range(0,len(x),width)],dict(mean_friends=100)
    monkeypatch.setattr(probe.population,'fast_batches',batches)
    rows=probe.nests(x,1,32,8)
    np.testing.assert_array_equal(np.concatenate(rows),np.concatenate(batches(x,1,8)[0]))
    with pytest.raises(ValueError,match='nest'):
        probe.nests(x,1,31,8)


def test_slot_limits_double_failure_and_empty_trace():
    # Keep one unit beyond the need / below the capacity. A quantity may
    # pass that test and still fail to cover an observed delivery.
    need=np.array([5]*5,dtype=np.float32)
    cap=need+1
    x=np.array([11,11,11,11,6.])
    y=np.array([0,0,0,0,5.])
    ordered=(np.array([2.]*5),np.array([2.]*5),np.array([.5]*5),need,cap,
             np.array([True,False,True,False,False]),np.array([2.,3.,5.,7.,50.]),
             np.array([True,False,False,True,True]),np.array([True,True,False,False,False]),
             np.array([True,False,True,False,True]),x,y)
    other=(np.array([6,7,6,9,10.]),np.array([0,5,5,4,0.]))
    r=probe.contrast(ordered,other)
    assert r['observed']==5 and r['both']==4 and r['gained']==1
    assert (r['lost_supply'],r['lost_room'],r['lost_both'])==(2,2,1)
    assert r['v_value']==17 and r['v_blocked']==10 and r['v_both_limits']==5
    assert r['v_room_storage']==5 and r['v_room_rare']==0
    assert r['s_all_7']==2 and r['s_room_2']==3 and r['s_supply_5']==5
    assert r['short_x']==3 and r['short_y']==2 and r['short_both']==2
    assert not any(probe.contrast([a[:0] for a in ordered], [a[:0] for a in other]).values())


def test_unchanged_tape_prefix_is_reattached_on_rewind():
    class Array(np.ndarray):
        def get(self):
            return np.asarray(self)
    b=SimpleNamespace(cp=np,wallet=np.ones((4,2)),first=np.array([0,-1,-1,1]),
                      tail=np.array([0,-1,-1,2]),top=np.array([3,0,7]).view(Array),
                      events=np.zeros((7,4),np.uint64),seen=np.array([-1,-1,0,-1]).view(Array),
                      status=np.full((2,4,3),-10).view(Array),locks=np.zeros(4))
    ids=np.array([0,1])
    next_col=b.events.view(np.int32)[:,7]
    next_col[:3]=[-1,2,-1]
    expected=b.events[:3].copy()
    f=probe.Branch(b,ids)
    for _ in range(2):
        b.first[1]=3
        b.tail[3]=4
        b.top[0]=5
        b.wallet[1,0]=0
        b.status[0,ids]=[3,2,1]
        b.seen[ids]=[1,0]
        next_col[2]=4
        assert f.check(False)==0
        f.rewind()
        np.testing.assert_array_equal(b.events[:3],expected)
        assert b.first[1]==-1 and b.tail[3]==2 and b.top[0]==3
        assert b.wallet.min()==1 and np.all(b.status==-10)
        assert b.seen.tolist()==[-1,-1,0,-1]
    next_col[2]=1
    with pytest.raises(ValueError,match='tail'):
        probe.Branch(b,ids)


def check_observations(row):
    assert row['people']>row['step']
    full,late,wide=(row[key] for key in ('full','no_prior_stock','wide'))
    for a,b,key in ((full,late,'effect_stock'),(late,wide,'effect_together')):
        s=row[key]
        assert s['extra']-s['missing']==b['direct']-a['direct']
        assert s['gains']-s['losses']==pytest.approx(b['value']-a['value'],abs=1.e-6)
        assert s['more']+s['fewer']<=row['people']
    for k,res in (('gates',late),('reversed_gates',full)):
        v=row[k]
        assert 0<=v['both']<=v['observed']<=res['direct']
        assert 0<=v['lost_room']+v['lost_supply']-v['lost_both']<=v['both']
        assert v['v_blocked']==pytest.approx(v['v_room']+v['v_supply']-v['v_both_limits'])
        assert 0<=v['v_blocked']<=v['v_value']<=res['value']+1e-5
        if 's_all_0' in v:
            for field,total in (('all','v_value'),('room','v_room'),('supply','v_supply')):
                assert sum(v[f's_{field}_{j}'] for j in range(8))==pytest.approx(v[total])
            assert sum(v[f's_room_{j}'] for j in (1,3,5,7))==pytest.approx(v['v_room_storage'])


ALL_DAYS=['mature','midday','all3000','all1500','split1500','split3000']


@pytest.mark.parametrize('label',ALL_DAYS)
def test_public_observations(label):
    src=Path(__file__).resolve().parents[1]/f'experiment_results/gpu_direct_order_{label}.json'
    doc=json.loads(src.read_text(encoding='utf-8'))
    assert doc['priority']==64 and doc['standard']==g.KERNEL
    assert doc['simulation_seed']==2161 and doc['day']==(1500 if '1500' in label else 3000)
    assert sorted(c['population'] for c in doc['cases'])==[100000,1000000]
    for c in doc['cases']:
        neg=c['control']
        assert neg['people']*100==neg['suppliers']==3200
        assert neg['full']==neg['wide']==neg['no_prior_stock']
        assert c['step']==512 and c['width']==4096 and c['groups']<=c['opportunities']
        assert len(c['rows'])==c['groups']*c['repeats']
        for r in c['rows']:
            check_observations(r)
        for t in range(c['repeats']):
            rows=[r for r in c['rows'] if r['trial']==t]
            assert len({r['group'] for r in rows})==len(rows)==c['groups']
            if label.startswith(('all','split')):
                assert c['groups']==c['opportunities']
                assert c['members']==sum(r['people'] for r in rows)
                totals=c['complete'][t]
                other=totals['other'] or {'direct':0}
                assert sum(r['full']['direct'] for r in rows)+other['direct']==totals['consumption']
                assert totals['consumption']+totals['inventory']==totals['trades']
                assert rows[-1]['before']+rows[-1]['people']<=c['population']
                assert all(a['before']+a['people']<=b['before'] for a,b in zip(rows,rows[1:]))


@pytest.mark.parametrize('label',ALL_DAYS)
def test_whole_day_requires_complete_nesting(label):
    src=Path(__file__).resolve().parents[1]/f'experiment_results/gpu_direct_order_{label}.json'
    doc=json.loads(src.read_text(encoding='utf-8'))
    if not label.startswith(('all','split')):
        with pytest.raises(ValueError,match='fully paired'):
            report.analyze(doc)
        return
    for case,r in zip(doc['cases'],report.analyze(doc)['results'],strict=True):
        assert r['direct']['base']==sum(d['consumption'] for d in case['complete'])
        for key in ('direct','buyers','value','units'):
            out=r[key]
            assert out['together']==pytest.approx(out['concurrent']+out['stock_interval'])
        if 'strata' in r['gates']:
            assert sum(a['part'] for a in r['gates']['strata'])==pytest.approx(1)
        if label.startswith('split'):
            v=r['gates']
            c=v['composition']
            assert c['conditional']==pytest.approx(c['low']-c['other'])
            assert c['conditional']+c['composition']==pytest.approx(v['rare_room']-v['other_rare_room'])
    case=doc['cases'][0]
    case['complete'][0]['consumption']+=1
    with pytest.raises(ValueError,match='daily purchases'):
        report.analyze(doc)


def test_composition_not_attributed_to_a_good_and_no_missing_stratum_imputed():
    v={}
    for j in range(8):
        # Rare more often in a consumer cell, equal within each cell.
        n,x=(8,4) if j%2==0 else (2,0)
        v.update({f's_all_{j}':10,f's_room_{j}':5 if j%2==0 else 0,
                  f'r_all_{j}':n,f'r_room_{j}':x})
    v.update(v_rare=40,v_room_rare=16)
    stats=report.mix_effects([v])
    assert stats['conditional']==0 and stats['composition']==pytest.approx(.3)
    assert stats['storage_rare']==.2 and stats['storage_other']==.8
    v.update(r_all_1=0, v_rare=38)
    assert report.mix_effects([v]) is None
    v.update(r_room_1=1)
    with pytest.raises(ValueError,match='Invalid conditional'):
        report.mix_effects([v])
