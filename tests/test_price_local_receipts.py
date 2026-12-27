from itertools import product

import numpy as np
import pytest

from scripts import price_local_receipts as r
from scripts.trace_inventory_circulation import TRADE


def trades():
    t = np.zeros(5, dtype=TRADE)
    t["actor"] = (0,0,0,1,1)
    t["peer"] = (1,1,2,2,2)
    t["inventory"] = (False,False,True,False,False)
    t["x"] = (1,2,0,2,2)
    t["y"] = (0,0,1,1,1)
    t["x_net"] = (1,2,3,4,5)
    t["y_net"] = (6,7,8,9,10)
    t["x_gross"] = t["x_net"]+1
    t["y_gross"] = t["y_net"]+2
    return t


def example():
    s = np.ones((3,3))
    ask = s*2
    role = np.zeros_like(ask)
    role[0,0] = r.ROLE_RETAILER
    t = trades()
    a = r.physical(t,ask,role,np.arange(1,4)**2)
    # The day starts with enough to cover every outgoing leg.
    before = 50*s
    closing = 100*s
    zero = 0*s
    extra, _ = r.bounds(t,before,s,closing,zero,ask,(zero,zero))
    a.update(extra)
    for k in r.SCORES:
        a[k] = np.array([3.,1.,0.])
    logs = [dict(accepted_trade_count=5,accepted_trade_volume=15.,inventory_trade_volume=43.,
                 proposed_trade_count=7,**{name:.75 for name in r.SCORES.values()})]
    return {k:x[None,:] for k,x in a.items()},logs


def test_two_barter_legs_and_no_multiple_credit_for_one_contact():
    data,logs = example()
    r.validate(data,logs)
    assert data["pay"].tolist()==[[2,2,0]]
    assert data["pay_value"].tolist()==[[34,46,0]]
    assert data["pay_diverse"].tolist()==[[1,0,0]]
    assert data["pay_both"].sum()==0
    assert data["pay_people"].tolist()==[[1,1,0]]
    assert data["chosen_retail"].tolist()==[[1,0,0]]
    assert data["pay_retail"].tolist()==[[2,0,0]]
    assert data["direct_net"].sum()==12
    assert data["leg_loss"].sum()==15
    assert data["pay_loss"].sum()==8


def test_multiple_contacts_alone_not_enough():
    t = trades()
    t["peer"][[1,4]] = [2,0]
    a = r.physical(t,np.ones((3,3)),np.zeros((3,3)),np.arange(1,4))
    assert a["pay_multiple_peers"].tolist()==[1,1,0]
    assert a["pay_both"].tolist()==[1,0,0]


@pytest.mark.parametrize("key,val",[("peer",0),("peer",3),("x",0),("y",3),("y_net",np.inf),
                                    ("x_gross",.1),("x_net",0),("actor",2)])
def test_bad_event(key,val):
    t = trades()
    t[key][0] = val
    with pytest.raises(ValueError):
        r.physical(t,np.ones((3,3)),np.zeros((3,3)),np.arange(1,4))


@pytest.mark.parametrize("key",["pay_people","change_net","pay","paid_value","paid","direct_net",
                                "exchange_media_score","monetary_score","chosen_retail","pay_multiple_peers"])
def test_accounting_rejects_bad_totals(key):
    d,l = example()
    d[key][0,0] += 10
    with pytest.raises((ValueError,AssertionError)):
        r.validate(d,l)


def test_same_day_before_vs_after_and_direct_receipt():
    n = 3
    a = np.zeros((n,2))
    t = np.zeros(2,dtype=TRADE)
    t["actor"] = [0,1]
    t["peer"] = [1,2]
    t["x"] = 1
    t["y"] = 0
    t["x_net"] = t["x_gross"] = 1
    t["y_net"] = t["y_gross"] = 4
    before = a.copy()
    before[0,0] = 4
    before[1,1] = before[2,1] = 1
    pay,_ = r.bounds(t,before,a,a,a,1+a,(a,a))
    assert pay["prior"][0]==pytest.approx(4.,abs=1.e-6)
    assert pay["tag_max"][0]==0.
    # An inbound payment only from a later actor cannot be brought forward.
    t["actor"] = [1,2]
    t["peer"] = [0,1]
    with pytest.raises(ValueError,match="not yet"):
        r.bounds(t,before,a,a,a,1+a,(a,a))


def test_own_inventory_acquired_then_spent_next_day_not_counted_twice():
    z = np.zeros((1,1))
    first, future = r.colour(z,z,z+7,z,(z,z),z,z,z,z+7,z)
    assert first[1][0,0]==0
    paid, more = r.colour(z+7,z+1,z+2,z,future,z,z,z+4,z,z)
    assert paid[1][0,0]==pytest.approx(4.,abs=1.e-6)
    assert paid[2][0,0]==4.
    assert more[0][0,0]==pytest.approx(2.,abs=1.e-6)
    paid,_ = r.colour(z+2,z,z,z,more,z,z,z+2,z,z)
    assert paid[2][0,0]<=2.
    with pytest.raises(ValueError,match="carried"):
        r.colour(z,z,z,z,(z+1,z),z,z,z,z,z)


def test_full_consume_loss_and_ambiguous_mixture():
    z = np.zeros((1,1))
    paid, after = r.colour(z+10,z+3,z+1,z+2,(z+5,z+5),z,z,z+4,z,z)
    assert paid[1][0,0]==0
    assert paid[2][0,0]==4
    assert after[1][0,0]<=1
    with pytest.raises(ValueError,match="disappeared"):
        r.colour(z,z,z,z,(z,z),z,z,z,z+4,z)


def test_all_integer_attributions_respect_the_interval():
    # Deliberately allow every possible order of stock depletion, no FIFO assumption.
    def splits(size,tagged,used):
        return range(max(0,used-(size-tagged)),min(used,tagged)+1)
    rows = []
    for initial,inc,got in product(range(4),range(3),range(3)):
        for origin in range(initial+1):
            total = initial+inc
            for use in range(total+1):
                for payment in range(total-use+1):
                    for lost in range(total-use-payment+got+1):
                        for spent in splits(total,origin,use):
                            for direct in splits(total-use,origin-spent,payment):
                                left = total-use-payment+got
                                tag = origin-spent-direct+got
                                for other in splits(left,tag,lost):
                                    rows.append((initial,inc,got,origin,use,payment,lost,left-lost,direct,tag-other))
    start,inc,got,old,use,pay,sent,end,exact,left = np.array(rows,dtype=float).T
    z = start*0
    limits, future = r.colour(start,use,end,z,(old,old),inc,z,pay,got,sent)
    assert np.all(limits[1]<=exact) and np.all(exact<=limits[2])
    assert np.all(future[0]<=left) and np.all(left<=future[1])


def test_archive_rejects_swapped_sources_or_truncated_data(tmp_path):
    d,l = example()
    path = tmp_path/"100_101.npz"
    key = dict(native="test")
    r.save_archive(path,key,l,[100,101],d,71)
    assert r.read_archive(path,key,l,[100,101])[1]["checks"]==[101]
    with pytest.raises(ValueError):
        r.read_archive(path,dict(native="wrong"),l,[100,101])
    with pytest.raises(FileExistsError):
        r.save_archive(path,key,l,[100,101],d,71)
    with path.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        r.read_archive(path,key,l,[100,101])


def test_no_claim_before_window():
    d,l = example()
    d["tag_max"][0,0]=1.
    with pytest.raises(ValueError,match="acquired"):
        r.check_matrix(d,l,100)


def test_float_spoilage_reporting_half_ulp_only():
    z = np.zeros((1,1))
    spoiled = np.array([[349385.34375]],dtype=np.float32)
    half = float(np.spacing(spoiled[0,0]))/2.
    gross = z+6861661.5
    later = z+4715319.891109521
    rounded = gross-later-spoiled
    _,interval = r.colour(z,z,rounded-.9*half,spoiled,(z,z),z,z,z,gross,later)
    assert interval[0][0,0] <= rounded[0,0]-.9*half
    for extra, loss in ((1.5,spoiled),(.9,spoiled.astype(float))):
        with pytest.raises(ValueError,match="disappeared"):
            r.colour(z,z,rounded-extra*half,loss,(z,z),z,z,z,gross,later)
