import numpy as np
import pytest

from scripts.price_customer_match import (LENGTH, comparisons, customer_pool, deliveries, period,
                                          strata, trading)
from scripts.trace_inventory_circulation import TRADE


def test_barter_legs_one_day_per_receiver_not_per_order():
    t = np.zeros(3, dtype=TRADE)
    t["actor"], t["peer"] = (1,1,2), (2,2,1)
    t["x"], t["y"] = (2,2,1), (1,1,2)
    t["x_net"], t["y_net"] = (7,2,3), (2,1,4)
    d = deliveries(t,4,3)
    np.testing.assert_array_equal(d[0],[(1*4+1)*4+2, (2*4+2)*4+1])
    np.testing.assert_array_equal(d[1],[6,13])
    empty = deliveries(t[:0],4,3)
    two = period([d]*2+[empty]*(LENGTH-2))
    three = period([d]*3+[empty]*(LENGTH-3))
    assert not len(customer_pool(two,three)[0])
    pool = customer_pool(three,three)
    assert len(pool[0])==2
    assert pool[1][0][0].tolist()==[3,3] and pool[1][0][1].tolist()==[18.,39.]
    sample = trading({451:d,452:empty,453:d},1,2,1,4)
    assert sample["sent"]==dict(days=[451,453],customers=1,bilateral=[451,453],net=12)
    assert sample["received"]["customers"]==0 and sample["received"]["net"]==0
    with pytest.raises(ValueError):
        period([d,d])
    t["x_net"][0] = 0.
    with pytest.raises(ValueError):
        deliveries(t,4,3)


def test_cohorts_use_booking_dates_quantity_and_direction_not_event_labels():
    n = 8
    members = np.full((n,3),-1,dtype=int)
    members[1]=[6,7,-1]
    members[7]=[1,-1,-1]
    keys = n*1+np.arange(2,n)
    days = np.array([3,5,6,11,3,3])
    amounts = np.array([1.,2.,1.,1.,1.,1.])
    data = [(days,amounts)]*2
    state = strata((keys,data), members)
    assert len(np.unique(state["seller"]))==1
    assert len(np.unique(state["contact_days"]))==5
    assert len(np.unique(state["volume"]))==6
    assert state["contact_days"][0]==state["contact_days"][1]
    assert state["contact_days"][-1]!=state["contact_days"][-2]


def test_prior_role_overlap_conditional_on_the_comparison_set():
    # 2/3 in group one and 1/5 in group two were prior role holders.
    group = np.repeat([3,8,11,22],[3,5,1,1])
    a = np.array([1,1,0,1,0,0,0,0,1,0],bool)
    b = np.array([0,1,1,0,1,0,0,0,1,1],bool)
    r = comparisons(group,a,{"later":b})
    assert r["cells"]==2 and r["exposed"]==3 and r["controls"]==5 and r["excluded"]==1
    v = r["results"]["later"]
    assert v["events"]==1 and v["total"]==2 and v["support"]==3
    assert v["expected"]==pytest.approx(4/3 + 1/5)
    assert v["role_rate"]==pytest.approx(1/3)
    assert v["control_rate"]==pytest.approx((2+1/4)/3)
    assert v["gap"]==pytest.approx(1/3-.75)
    matched = comparisons(group[:1],a[:1],{"event":b[:1]})
    assert matched["cells"]==matched["exposed"]==0
    assert matched["results"]["event"]["gap"] is None
    assert matched["results"]["event"]["expected"] is None
    with pytest.raises(ValueError):
        comparisons(group,a,{"later":b[:-1]})


def test_grouping_is_invariant_to_identity_and_order():
    rng = np.random.default_rng(2160)
    for _ in range(15):
        group = rng.integers(30,75,size=320)
        a,b = rng.random((2,320)) < .2
        expected, num, events, rate = 0.,0,0,0.
        for g in set(group):
            mask = group==g
            total,old,new,both = mask.sum(),a[mask].sum(),b[mask].sum(),(a[mask]&b[mask]).sum()
            if 0<old<total:
                num += old
                events += both
                expected += old*new/total
                rate += old*(new-both)/(total-old)
        order = rng.permutation(len(group))
        r = comparisons(group[order]*50,a[order],{"future":b[order]})
        assert r["exposed"]==num
        v = r["results"]["future"]
        assert v["events"]==events
        assert v["expected"]==pytest.approx(expected)
        assert v["control_rate"]==pytest.approx(rate/num)
