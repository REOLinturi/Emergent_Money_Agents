import numpy as np
import pytest

from scripts import price_timeline as t


def sample(n):
    rows=[dict(cycle=i+1,proposed=10+i,trades=i+2,known=min(100,i+1),
               total=9.0,step=8.5,report=.4,write=.1,saved=((i+1)%5==0)) for i in range(n)]
    data=[dict({k:2. for k in t.FIELDS if k not in x},
               cycle=x["cycle"],accepted_trade_count=x["trades"],proposed_trade_count=x["proposed"])
          for x in rows]
    return data,rows


def test_uneven_buckets_stay_matched_without_dropping_days():
    data,rows=sample(253)
    rows[-1].update(total=10.4,step=9.9)
    values=np.array(t.dated(data,rows))
    assert values.shape==(253,len(t.FIELDS))
    blocks=t.workload(rows[100:][::-1])
    assert [b["n"] for b in blocks]==[31,31,31,30,30]
    assert blocks[-1]["excess"]==1 and blocks[-1]["peak"]==10.4
    stats=t.time_groups(rows[100:])
    assert stats["total"]["n"]==153 and stats["saved"]["n"]==30
    assert stats["plain"]["n"]==123
    with pytest.raises(ValueError):
        t.workload(rows)


@pytest.mark.parametrize("key",["timing","contacts","totals","trades","dates","writes","values"])
def test_inconsistent_rows_do_not_publish(key):
    data,rows=sample(250)
    if key=="timing":
        rows[87]["step"]=9.5
    if key=="contacts":
        rows[100]["known"]=99
    if key=="totals":
        data[52]["production_time_value"]=0.
    if key=="trades":
        data[1]["proposed_trade_count"]+=1
    if key=="dates":
        rows[55]["cycle"]=57
    if key=="writes":
        rows[204]["saved"]=False
    if key=="values":
        data[11]["stock_total"]=float("nan")
    with pytest.raises(ValueError):
        t.dated(data,rows)


def test_separate_check_is_not_the_next_measured_step():
    a=[dict(step=c,timed=c<=500,accepted=c,attempts=c+2,
            balance=dict(unmet_base=1,people=10000,cells=1000000,max_balance_share=.02,under_with_time=1),
            delivered=dict(missing=1,hidden_by_volume=1)) for c in (101,201,251,501)]
    assert t.material_summary(a,500)==dict(accepted=1054,attempts=1062)
    with pytest.raises(ValueError):
        t.material_summary(a+a[-1:],500)
    a[-1]["timed"]=True
    with pytest.raises(ValueError):
        t.material_summary(a,500)
