"""Receipt replay: size bounds, coverage failures and published CUDA checks."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import gpu_exchange as g, gpu_history_joint as joint, gpu_history_slip as slip
from scripts import gpu_route_tiles as rt, gpu_scale_ledger as lab


@pytest.mark.parametrize('bad', [
    (10000,16000001,10,25600),(20000,32000000,51,25600),(10000,1,1,12800),
    (10000,1,0,6400),(10000,1,100,30000),(10000,0,100,3200),(10,100,5,1600)
])
def test_bad_limit(bad):
    with pytest.raises(ValueError):
        lab.plan(*bad)


@pytest.mark.parametrize('tile',[1600,3200,6400,12800,25600])
@pytest.mark.parametrize(('base','copies'),[(10000,100),(20000,50)])
def test_two_ends_even_at_uneven_tile_edges(tile,base,copies):
    plan=lab.plan(base,base*1600,copies,tile)
    assert plan['capture_limit']==1_600_000_000 and plan['people']==1_000_000
    spans=[]
    for lo in range(0,plan['people'],tile):
        hi=min(plan['people'],lo+tile)
        span=(hi-1)//base-lo//base+1
        spans.append(span)
        assert 0<2*span<=lab.BATCH
        assert min(span*2,copies)*base*1600<=plan['max_rows']
    assert len(spans)==plan['tiles'] and max(spans)<=plan['span']
    assert plan['host_slab']==(plan['max_rows']+lab.BATCH)*32


def test_repeated_or_dropped_legs_and_inconsistent_totals():
    size=lab.plan(10000,12,10,25600)
    data=dict(raw=range(12),used=13,routes={name:np.ones(100) for name in rt.ROUTES})
    totals=np.full((len(rt.ROUTES),100),10.)
    counts=np.array([120,120])
    assert lab.verify(size,totals,counts,130,220,data)==0
    for legs,used,views in (([119,120],130,220),([120,121],130,220),([120,120],129,220),
                            ([120,120],130,119),([120,120],130,241)):
        with pytest.raises(ValueError,match='Coverage'):
            lab.verify(size,totals,np.array(legs),used,views,data)
    totals[-1,-1]+=1.e-4
    with pytest.raises(AssertionError,match='Changed measurement'):
        lab.verify(size,totals,counts,130,220,data)
    totals[-1,-1]=np.nan
    with pytest.raises(ValueError):
        lab.verify(size,totals,counts,130,220,data)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


@pytest.mark.parametrize(('key','start','copies'),[('mature',3001,[10,100]),('opening',11,[100,10])])
def test_receipt_readdressing(key,start,copies):
    path=Path(__file__).resolve().parents[1]/'experiment_results'/('gpu_scale_ledger_'+key+'.json')
    doc=json.loads(path.read_bytes())
    original=doc['original']
    assert doc['schema']==1 and doc['priority']==64 and original['standard']==g.KERNEL
    assert doc['receipt_batch']==lab.BATCH and doc['repeats']==3
    assert doc['transit']==digest(slip.source())
    assert doc['lift']==digest(slip.source()+'\n'+lab.SRC.read_text(encoding='utf-8'))
    assert [original[k] for k in ('quote','emitter','reader')]==[digest(s) for s in joint.sources(guarded=True)]
    assert original['base']==10000 and original['seed']==2161
    assert original['days']==list(range(start,start+10)) and original['entries']>original['trades']>0
    assert (original['source'] is None)==(key=='opening')
    if key=='mature':
        frames=json.loads((path.parent/'gpu_history_size_archive36.json').read_bytes())['rows']
        assert any(row['state']==original['source'] and row['day']==3000 for row in frames)
    for k,item in zip(copies,doc['results'],strict=True):
        shape=lab.plan(original['base'],original['trades'],k,25600)
        trades=shape['capture_limit']
        assert item['shape']==shape and item['counts']==shape['people']*800
        assert item['used']==[original['entries']*k]*3
        assert item['legs']==[[trades]*2]*3
        assert 0<=item['individual']<=1 and 0<=item['route']<=1
        assert trades<=item['views']<=2*trades
        rows=item['rows']
        assert sum(r['count'] for r in rows)==shape['people'] and len(rows)==shape['tiles']
        assert sum(r['views'] for r in rows)==item['views']
        assert item['mirrored_bytes']==sum(r['host'] for r in rows)==item['views']*24
        assert item['slab']==max(r['host'] for r in rows)<=shape['host_slab']
        assert max(max(r['residual']) for r in rows)==item['individual']
        assert np.array_equal(np.sum([r['occupied'] for r in rows],axis=0),item['used'])
        assert 0<item['slot_share']==max(max(r['occupied']) for r in rows)/shape['slots']<1
        assert all(len(r['seconds'])==3 and min(r['seconds'])>0 and r['make']>0 for r in rows)
        assert np.allclose(np.sum([r['seconds'] for r in rows],axis=0),item['seconds'],atol=1.e-9,rtol=0.)
        assert np.median(item['seconds'])==item['median']
