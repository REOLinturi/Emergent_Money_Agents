"""Short windows use opening prices and buyer counts, never sums of ratios."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import gpu_basket_mix as mix, gpu_exchange as g


def case():
    stats = {'population': 3, 'consumption': 4, 'inventory': 5, 'accepted': 9}
    per_owner = np.zeros((2,3,3), dtype=np.int32)
    per_owner[:, :, 1] = [[1,0,3],[2,1,2]]
    per_owner[:, :, 0] = per_owner[:, :, 1]
    fields = {k:np.zeros(100) for k in mix.LEGS + mix.COUNTS}
    for k,v in zip(mix.COUNTS,(4,3,2,5,4),strict=True):
        fields[k][0] = v
    for k in ('direct','direct_edges'):
        fields[k][0] -= 1
        fields[k][99] = 1
    for k,v in zip(mix.LEGS,(2,4,0.5,9,10,1,12,16,26),strict=True):
        fields[k][99] = v
    fields['turnover'][0] = fields['direct_net'][0] = 4
    price = np.ones(100)
    price[99] = 3
    return dict.fromkeys(mix.OUTCOMES,0.5),stats,per_owner,fields,price


def test_repeated_payments_do_not_inflate_buyers_or_gross_turnover():
    data = case()
    reading = mix.daily(*data)
    assert (reading['buyers'], reading['max_purchases'], reading['one_purchase']) == (2,3,1)
    assert reading['direct_edges'] == 3 and reading['direct'] == 4
    assert reading['turnover'] == 82 and reading['direct_net'] == 10
    assert reading['direct_units'] == 6 and reading['consumed'] == 36
    data[3]['direct_edges'][0] = 0
    with pytest.raises(ValueError,match='Incomplete buyer'):
        mix.daily(*data)
    data = case()
    data[3]['turnover'] += data[3]['pay_loss']
    with pytest.raises(ValueError,match='two-way'):
        mix.daily(*data)


def test_weighted_routes_do_not_add_unobserved_rare_payments():
    data = case()
    result = mix.daily(*data)
    gross = data[3]['turnover']
    routes = {k:np.zeros(100) for k in mix.money.ROUTE}
    routes['issued'] = gross*10
    routes['medium'][99] = 3
    reports = {k:np.tile(v,(10,1)) for k,v in data[3].items()}
    win = mix.window(reports, routes, data[4])
    assert win['rare_medium'] == 0 and win['medium'] == 9
    assert win['rare_issued'] == 40 and win['issued'] == 820
    record = dict(baskets=win, settled=90, days=[dict(mix=result,trades=9)]*10)
    mix.verify(record)
    win['issued'] = 300
    with pytest.raises(ValueError,match='valuations'):
        mix.verify(record)
    reports['turnover'][0,0] = 1
    with pytest.raises(ValueError,match='turnover'):
        mix.window(reports,routes,data[4])


@pytest.mark.parametrize('bad',[np.ones(99), np.zeros(100), -np.ones(100), np.full(100,np.nan)])
def test_bad_weights(bad):
    with pytest.raises(ValueError, match='weights'):
        mix.price_vector(bad)


def test_within_product_effect_is_not_imputed_for_new_products():
    def sample(count, value):
        return dict(opening='start', by_good=dict(direct=count+[0]*97,direct_net=value+[0]*97))
    a = sample([2,2,0],[12,4,0])
    b = sample([2,1,1],[8,2,5])
    split = mix.decompose(a,b)
    assert split['common'] == 2 and split['smaller'] == 1
    assert split['within'] == -0.25
    assert split['mix'] == -0.125
    assert split['support'] == 0.3125
    assert split['change'] == -0.0625
    with pytest.raises(ValueError,match='common prices'):
        mix.decompose(a,{**b,'opening':'end'})


@pytest.mark.parametrize(('tag','start'),[('c',3000),('d',1500),('e',500)])
def test_published_windows(tag,start):
    first=None
    for copies in (1,5):
        root=Path(__file__).resolve().parents[1]/'experiment_results'
        path=root/f'gpu_basket_mix_{tag}{20*copies}k.json'
        doc=json.loads(path.read_text(encoding='utf-8'))
        assert doc['day']==start and doc['copies']==copies and doc['priority']==64
        assert doc['n']==20_000 and doc['standard']==g.KERNEL
        audit,*runs=doc['windows']
        assert audit['audit'] and audit['budget']['n']==20_000
        for key in ('direct','direct_edges','direct_net','consumed'):
            assert audit['errors']['daily'][key][0]==0
        identity=(doc['state'],doc['script'],doc['basket_probe'],audit['baskets']['opening'])
        if first is None:
            first=identity
        assert identity==first
        widths=[512,1024] if copies==1 else [512,2048,4096]
        order=[w['group_limit'] for w in runs]
        assert order==order[::-1] and sorted(order)==sorted(widths*2)
        for w in (audit,*runs):
            mix.verify(w)
            assert w['baskets']['opening']==identity[-1]
            assert w['guarded'] and w['transit'] and w['shared']
            assert w['elapsed']>=w['through_days']>0
            assert w['short']==w['settled'] and w['saved_receipts']==24*w['settled']
            assert w['budget']['chunk']==4194304
            assert [r['day'] for r in w['days']]==list(range(start+1,start+11))
            assert all(row['contacts']==100 for row in w['days'])
            if w is not audit:
                assert not w['audit'] and w['budget']['n']==20_000*copies and w['width']==4096

        def pooled(width):
            trials=[w for w in runs if w['group_limit']==width]
            return dict(opening=identity[-1],by_good={k:np.sum(
                [w['baskets']['by_good'][k] for w in trials],axis=0)
                for k in ('direct','direct_net')})
        a=pooled(512)
        for width in widths[1:]:
            b=pooled(width)
            result=mix.decompose(a,b)
            def value(book):
                arr=book['by_good']
                return arr['direct_net'].sum()/arr['direct'].sum()
            assert result['change']==pytest.approx(value(b)/value(a)-1)
            assert result['within']+result['mix']+result['support']==pytest.approx(result['change'])
