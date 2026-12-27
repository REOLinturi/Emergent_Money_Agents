import numpy as np
import pytest

from scripts import price_supplier_activity as a
from scripts.trace_inventory_circulation import TRADE


def deals(*rows):
    """Agent zero buys x for inventory or immediate use; the peer always banks its payment."""
    t = np.zeros(len(rows), dtype=TRADE)
    for i,(who,peer,inventory,x,amount,money) in enumerate(rows):
        t["actor"][i] = who
        t["peer"][i] = peer
        t["inventory"][i] = inventory
        t["x"][i] = x
        t["y"][i] = 1-x
        t["x_net"][i] = amount
        t["y_net"][i] = money
        t["x_gross"][i] = amount*1.1
        t["y_gross"][i] = money*1.1
    return t


def build(opening=0.):
    start = np.zeros((6,2))
    start[0,0] = opening
    return a.Period(start,np.array([0])),np.zeros_like(start)


def day(field, period):
    return float(period[field][0])


def test_noninventory_not_booked_twice_or_counted_as_spendable():
    p, nothing = build()
    amounts = p.add(deals((0,2,False,0,9,2), (1,0,False,1,1,.6),
                          (0,4,True,0,.4,1)),nothing,nothing)
    assert amounts["received"][0] == 1
    assert amounts["direct"][0] == 9
    assert amounts["payment"][0] == .6
    result = p.finish(1)
    assert result["regular"]["received"][0]==1
    assert result["regular"]["initiated"][0]==result["regular"]["payment"][0]==0
    assert result["small"]["received"][0]==1
    assert result["regular"]["delivered"][0]==0


def test_repeated_receipts_from_same_agent_do_not_prove_assembly():
    p, zero = build()
    trade = deals((0,1,True,0,12,1), (0,1,True,0,14,1),
                  (2,0,True,0,10,1), (3,0,True,0,10,1))
    p.add(trade,zero,zero)
    period = p.finish(1)
    assert 19.99 < day("other",period)<20
    assert day("several_sources",period)==0
    assert 9.99 < day("several_buyers",period)<10


def test_distinct_sources_not_needed_when_one_would_suffice():
    p, zero = build()
    p.add(deals((0,1,True,0,10,1), (0,2,True,0,1,1),
                (5,0,True,0,8,1)),zero,zero)
    period = p.finish(1)
    assert day("several_sources",period)==0
    assert 7.99 < day("other",period)<8


@pytest.mark.parametrize("opening,legs,expect",[
    (3, [(1,10),(2,10),(3,-7),(4,-9)],(13,13,3,4)),
    (16,[(1,10),(2,10),(3,-7),(4,-9)],(0,0,0,0)),
    (0, [(1,12),(1,-10)],(10,0,0,0)),
    (0, [(1,12),(2,10),(1,-6),(3,-9)],(15,9,0,0)),
    (0, [(1,8),(2,8),(3,8),(1,-3),(4,-8),(5,-9)],(20,17,9,8)),
])
def test_cancel_every_potential_bilateral_return(opening,legs,expect):
    p, zero = build(opening)
    p.add(deals(*[(0,i,True,0,v,2) if v>0 else (i,0,False,0,-v,1)
                  for i,v in legs]),zero,zero)
    r = p.finish(1)
    out = [day(k,r) for k in ("total","other","several_sources","several_buyers")]
    np.testing.assert_allclose(out,expect,atol=.00001)


def test_later_production_cannot_be_used_to_fund_earlier_delivery():
    p, zero = build()
    p.add(deals((0,1,True,0,7,1),(3,0,False,0,5,1)),zero,zero)
    late = zero.copy()
    late[0,0] = 8
    p.add(deals(),late,zero)
    r = p.finish(2)
    assert day("total",r)==0
    assert 4.99 < day("prefix",r)<5
    x = a.check(a.outcomes(a.pair([r,r]),np.array([0]),0,1))
    assert x["regular_both"]==x["prefix_tenth"]==x["active_prefix"]==1
    assert x["active_other"]==x["total"]==0


def test_no_activity_is_not_evidence_of_any_bound():
    p, zero = build(50.)
    p.add(deals(),zero,zero)
    q = p.finish(1)
    r = a.check(a.outcomes(a.pair([q,q]),np.array([0]),0,1))
    assert r["no_delivered"]==r["no_received"]==r["absent"]==r["regular_neither"]==1
    assert r["prefix"]==r["total"]==r["other"]==0
    assert not any(a.check(a.outcomes(a.pair([q,q]),np.array([],int),0,1)).values())


def test_error_allowance_and_gate_on_both_periods():
    p, z = build()
    p.add(deals((0,1,True,0,8,1),(3,0,False,0,1,1)),z,z)
    q = p.finish(1)
    assert day("prefix",q)<1
    u, _ = build()
    u.add(deals((0,2,True,0,8,1),(4,0,False,0,.5,1)),z,z)
    data = a.pair([q,u.finish(1)])
    r = a.check(a.outcomes(data,np.array([0]),0,1))
    assert r["regular_both"]==r["total"]==r["other"]==0
    assert r["small_both"]==r["regular_received"]==1
    r["both_sides"]=1
    with pytest.raises(ValueError):
        a.check(r)


def test_nonadjacent_halves_cannot_satisfy_both_tests():
    p,zero = build()
    p.add(deals((0,1,True,0,5,1)),zero,zero)
    u,_ = build(10.)
    u.add(deals((3,0,False,0,5,1)),zero,zero)
    r = a.check(a.outcomes(a.pair([p.finish(1),u.finish(1)]),np.array([0]),0,1))
    assert r["regular_both"]==r["small_both"]==0
    assert r["regular_neither"]==r["small_neither"]==1
    assert r["absent"]==r["no_received"]==r["no_delivered"]==0


def test_no_support_for_impossible_inventory_use():
    p,zero = build()
    p.add(deals((0,2,False,0,10,1),(3,0,True,0,7,1)),zero,zero)
    with pytest.raises(ValueError,match="explain"):
        p.finish(1)
    with pytest.raises(ValueError,match="Incomplete"):
        p.finish()
    with pytest.raises(ValueError,match="Invalid daily"):
        p.add(deals(),zero-1,zero)


@pytest.mark.parametrize("field,bad",[("peer",0),("x",2),("x_net",0),("y_net",np.nan)])
def test_bad_delivery(field,bad):
    p,zero = build()
    t = deals((0,1,True,0,2,1))
    t[field][:] = bad
    if field=="y_net":
        t["peer"][:] = 0
        t["actor"][:] = 1
        t["x"][:] = 1
        t["y"][:] = 0
    with pytest.raises(ValueError):
        p.add(t,zero,zero)


def test_all_small_static_origin_assignments_allow_no_larger_bound():
    # Ignore all timing, losses and restrictions. Enumerate who could cover every unit:
    # source 0 is free stock or production, 1..3 are the trading partners.
    from itertools import product

    scenarios, expected = [], []
    for initial,*incoming in product(range(3), repeat=4):
        for outgoing in product(range(3), repeat=3):
            if sum(outgoing)>min(4,initial+sum(incoming)):
                continue
            targets = np.repeat([1,2,3],outgoing).tolist()
            best = [sum(outgoing)]*3
            for supply in product(range(4), repeat=len(targets)):
                if any(supply.count(k)>x for k,x in enumerate([initial]+incoming)):
                    continue
                moved = [(src,dst) for src,dst in zip(supply,targets,strict=True) if src and src!=dst]
                scores = (len(moved), *(len(moved)-max((sum(v[j]==k for v in moved)
                                                        for k in (1,2,3))) for j in (0,1)))
                best = list(map(min,best,scores))
            scenarios.append((initial,incoming,outgoing))
            expected.append(best)
    n = 4
    def leg(side):
        pairs = [(idx*n+k,qty) for idx,item in enumerate(scenarios)
                 for k,qty in enumerate(item[side],1) if qty]
        return [tuple(map(np.array,zip(*pairs,strict=True)))]
    returned,top,_,outgoing = a.customers(leg(1),leg(2),len(scenarios),n)
    left = outgoing-returned-np.array([x[0] for x in scenarios])
    actual = np.maximum(0.,np.stack([left,left-top["source"],left-top["receiver"]],axis=1))
    np.testing.assert_array_equal(actual,np.array(expected))
