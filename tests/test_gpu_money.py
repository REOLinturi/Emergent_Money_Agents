"""Pure CPU regressions. Real receipts and full state are tested by money_check."""
import json
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.parallel_lab import money_flow as flow, money_journal as journal, tower


def blank():
    return {k:np.zeros(100) for k in (*flow.DAILY,'pay_distinct_x','exchange_score','consumed')}


def panel():
    fields = blank()
    record = {k:np.stack([v,v]) for k,v in fields.items()}
    for key in flow.ROUTE:
        record[key] = np.zeros(100)
        record[key+'_private'] = np.zeros(100)
    record.update(opening_cost=np.ones(100),cycle=np.array([21,22]))
    return record


def test_no_payment_has_no_leader_or_denominator():
    row = flow.headline(1,blank())
    assert row['payments']==row['both_count']==0 and 'new' not in row
    assert row['pay_leader'] is row['rare']['pay'] is row['hhi'] is None
    assert json.loads(json.dumps(row,allow_nan=False))==row


def test_separate_paid_leg_stock_and_two_way_legs():
    f=blank()
    f['pay'][3],f['pay'][31]=1,2
    f['pay_value'][3],f['pay_value'][31]=12,4
    f['direct'][80]=3
    f['active'][5]=1
    f['change'][81]=1
    f['consumed'][31]=9
    row=flow.headline(8,f,np.abs(np.arange(100)-32))
    assert (row['trades'],row['payments'],row['both_count'])==(4,3,8)
    assert row['pay_leader']==31 and row['pay_value_leader']==3
    assert row['rare']['pay']==1/3 and row['new']['pay']==2/3
    assert row['rare']['pay_value']==.75 and row['rare']['both']==.25
    assert row['upper']['direct']==row['upper']['change']==1
    assert row['new']['consumed']==1


def test_reject_invalid_ledger():
    for key,value in [('pay',1),('direct',2),('pay_both',1),('prior_value',1),
                      ('pay_net',float('nan')),('active',-1)]:
        f=blank()
        f[key][5]=value
        with pytest.raises(ValueError):
            flow.headline(5,f)


def test_lag_and_quotes_control_group_and_coverage():
    p=panel()
    p['issued'][[1,40]]=1
    p['medium'][40]=1.
    p['opening_cost'][40]=3.
    first=journal.window(p)
    assert 'new' not in first['groups'] and first['low_before'] is None
    assert first['coverage']==.75 and first['groups']['rare']['issued']==.25
    p['lagged_consumption']=np.abs(np.arange(100)-40)
    p['consumed'][0,40]=1.e9
    r=journal.window(p)
    assert r['groups']['new']['medium']==1 and r['groups']['rare']['medium']==0
    assert len(r['low_before'])==25 and r['start']==21 and r['through']==22
    p['cycle'][0]=19
    with pytest.raises(ValueError):
        journal.window(p)


def test_continuation_does_not_invent_prefix(monkeypatch,tmp_path):
    p=panel()
    book=SimpleNamespace(next=21,days=[],sha="abc",used=3,size=8)
    def end(e,record,stat):
        book.days.append(0)
        book.next+=1
        return flow.headline(e.cycle,blank())
    def close():
        book.days.clear()
        return p
    book.end=end
    book.close_window=close
    monkeypatch.setattr(flow,'MoneyBook',lambda _:book)
    result=journal.Journal(None,tmp_path)
    result.record(SimpleNamespace(cycle=21),{}, {},False)
    with pytest.raises(ValueError):
        result.packet(21)
    result.record(SimpleNamespace(cycle=22),{}, {},True)
    packet=result.packet(22)
    assert packet['start']==21 and packet['through']==22 and packet['windows']==1
    assert len(result.daily.read_text().splitlines())==2
    with np.load(tmp_path/'money/0000022.npz',allow_pickle=False) as data:
        assert data['cycle'].tolist()==[21,22]
    assert json.loads(result.windows.read_bytes())['occupancy']==3/8


def test_observer_headroom_is_additive_not_a_changed_experiment():
    base=tower.requirements(10000,3000,500)
    extra=tower.requirements(10000,3000,500,money=True)
    for k in ('goods','population','active','width','pages','device_bytes','target'):
        assert base[k]==extra[k]
    assert extra['free_disk_needed']>base['free_disk_needed']
    assert extra['free_device_needed']>=base['free_device_needed']+flow.extra_bytes(10000)
    assert flow.capacity(100000)<2**31
    for n in (100,100001):
        with pytest.raises(ValueError):
            flow.capacity(n)
