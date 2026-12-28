"""Cross-check physical and opening-price weights without a GPU or a raw checkpoint."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import gpu_consumption_sources as sources, gpu_exchange as g


def example():
    s={k:np.zeros((10,100)) for k in sources.FIELDS}
    s['opening_cost']=np.ones(100)
    s['opening_cost'][0]=3.
    s['direct_net'][:,0]=2
    s['direct'][:,0]=2
    s['direct_edges'][:,0]=1
    s['active_net'][:,1]=11
    s['change_net'][:,2]=7
    s['pay_net'][:,3]=3
    s['leg_loss'][:,0]=1
    s['spoilage'][:,1]=1
    s['stock'][:,0]=np.arange(11,21)
    s['consumed'][:,:2]=[2,8]
    s['production'][:,:2]=[4,9]
    s['turnover'][:,:4]=[3,11,7,3]
    previous=np.zeros(100)
    previous[0]=10
    rows=[dict(cycle=i,stock_consumption_total=5,production_total=13,
               surplus_output_total=10,accepted_trade_volume=13) for i in range(101,111)]
    h=[None]*len(g.PRODUCTS)
    for k in ('direct','direct_edges','consumed'):
        h[g.PRODUCTS.index(k)]=s[k].sum(0)
    h[g.PRODUCTS.index('issued')]=s['turnover'].sum(0)*s['opening_cost']
    return s,rows,h,previous


def test_price_mix_and_stock_change_are_not_absorbed_in_direct():
    a=sources.split(*example())
    b=sources.summarize([a])
    assert b['units']==dict(bought=.2, stock=.5, made=.3, gap=0, mass_gap=0)
    assert b['repeat']==2 and b['share']==b['physical_share']==6/14
    s,rows,totals,prior=example()
    prior[0]=0
    with pytest.raises(ValueError,match='Empty basket'):
        sources.split(s,rows,totals,prior)
    prior[0]=9
    changed=sources.split(s,rows,totals,prior)
    assert changed['mass_gap']==1 and changed['gap']==0
    assert a['share']==changed['share'] and a['physical_value']!=changed['physical_value']


@pytest.mark.parametrize('bad',['weights','calendar','missing','double','not_purchase'])
def test_bad_sources_are_rejected(bad):
    s,rows,totals,prior=example()
    if bad=='calendar':
        with pytest.raises(ValueError,match='Misaligned'):
            sources.paired([dict(end=200)],[])
        return
    if bad=='weights':
        s['opening_cost'][0]=np.nan
    if bad=='missing':
        s['stock']=s['stock'][1:]
    if bad=='double':
        s['turnover'][1,0]+=1
    if bad=='not_purchase':
        rows[0]['accepted_trade_volume']+=1
    with pytest.raises((ValueError,AssertionError)):
        sources.split(s,rows,totals,prior)


def test_published_quantities_and_events():
    path=Path(__file__).resolve().parents[1]/'experiment_results/gpu_consumption_sources_complete.json'
    series=json.loads(path.read_text(encoding='utf-8'))['series']
    assert [(b['population'],b['seed']) for b in series]==[
        *((10000,i) for i in range(2161,2166)),(20000,2161)]
    assert len({b['series'] for b in series})==6
    for run in series:
        windows=run['blocks']
        assert [(a['first'],a['end']) for a in windows]==[(i-9,i) for i in range(110,3001,10)]
        assert sources.summarize(windows)==run['summary']
        assert run['summary']['relative_peak']<1e-4 and run['summary']['units']['mass_gap']<1e-5
        for phase in run['phases']:
            part=[w for w in windows if phase['first']<=w['first']<=phase['end']]
            assert sources.summarize(part)==phase
        assert sum(p['count'] for p in run['phases'])==len(windows)
        keyed={w['end']:w for w in windows}
        for swing in run['swings']:
            high,low=(keyed[swing[f]] for f in ('peak','trough'))
            assert low['end']>high['end'] and low['share']-high['share']==swing['change']
            assert low['direct_count']-high['direct_count']==swing['count_delta']
