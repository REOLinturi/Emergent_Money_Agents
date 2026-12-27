"""An opening exchange is not necessarily still feasible after another purchase."""
import numpy as np
import pytest

from scripts.price_shelf_boundaries import observations, validate_counts, group_by_partner
from scripts.trace_inventory_circulation import TRADE


def quote(pay, joint, feasible, y=0, x=2, stage=1):
    raw = np.array([pay, joint, feasible | y, feasible, y], np.uint32)
    d = {k:np.array([value]) for k,value in dict(
        a=4,b=3,x=x,phase=stage,gate=1.,maximum=3000,attempts=0,wants=True,out=False,
        pay=bool(pay),joint=bool(joint)).items()}
    e = dict(actual=np.array([bool(feasible)]),available=np.array([True]),
             net_y=np.array([bool(y and not feasible)]))
    return d,e,raw


def outcomes(start, end, rows=()):
    t = np.zeros(len(rows), dtype=TRADE)
    for i, (peer, inv, x, y) in enumerate(rows):
        t["actor"][i] = 4
        t["peer"][i] = peer
        t["inventory"][i] = inv
        t["x"][i] = x
        t["y"][i] = y
    result = observations(5,t,*[item for k in range(3) for item in (start[k],end[k])])
    totals = {k:int(mask.sum()) for k,mask in result.items()}
    validate_counts(totals)
    return {k for k,v in totals.items() if v}


def test_spent_elsewhere_in_the_same_stage():
    r = outcomes(quote(1,1,1),quote(0,0,0),[(2,1,5,0)])
    assert {"missed_depleted","missed_paid_elsewhere","missed_offers_zero",
            "missed_only_g0","g0_used","lost_payments"} <= r
    with pytest.raises(ValueError,match="disappeared"):
        outcomes(quote(1,1,1),quote(0,0,0),[(2,0,5,0)])


def test_stock_replaced_within_session_and_peer_full():
    r = outcomes(quote(1,1,1),quote(1,0,0),[(3,1,5,0),(2,1,0,4)])
    assert {"missed_still_held","missed_no_room","acceptance_lost","g0_used"} <= r
    assert "missed_depleted" not in r
    with pytest.raises(ValueError,match="credit"):
        outcomes(quote(1,1,1),quote(1,0,0),[(2,1,5,0)])


@pytest.mark.parametrize("peer,key",[(2,"different_x"),(3,"same_x")])
def test_partial_purchase_not_a_miss(peer,key):
    r = outcomes(quote(1,1,1),quote(0,0,0),[(peer,1,2,0)])
    assert key in r and "missed" not in r


def test_exchange_media_masks_count_opportunities_not_payment_pairs():
    y = (1<<29) | 1
    r = outcomes(quote(y,y,0,y),quote(y,y,0,1))
    assert {"first_rare_waiver","first_common_waiver","first_g0_waiver",
            "last_g0_only_y","last_rare_waiver"} <= r
    assert "last_common_waiver" not in r
    with pytest.raises(ValueError,match="payment membership"):
        outcomes(quote(4,4,0,4),quote(0,0,0))


def test_multiple_candidates_are_distinguished_from_multiple_sales():
    rows = [(2,1,7,0),(3,1,6,9),(3,1,6,9)]
    p = (1 << 9) | 1
    r = outcomes(quote(p,p,p),quote(0,0,0),rows)
    assert {"missed_partner_mix","missed_many","missed_mixed"} <= r
    assert not {"missed_paid_elsewhere","missed_paid_same_partner"} & r


def test_partner_ledger_unknown_pair_and_repetitions():
    got = group_by_partner(np.array([2,4,2,2]),np.array([2,4,0,2]),np.array([0,2,3,4,5]))
    np.testing.assert_array_equal(got, [0,5,0,16,0])
    np.testing.assert_array_equal(group_by_partner(np.array([],int),np.array([],int),np.array([0])),[0])
