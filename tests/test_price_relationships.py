import numpy as np
import pytest

from scripts.price_relationships import (
    Contact, N, TODAY, align, calendar, collect, extend, lookup_days, mask_counts, pack,
    present, prospective, qualified, schedule, support, JOBS, POLICIES,
)


def records(items, g=1):
    """The daily material limit for g1 is 4."""
    legs = [np.asarray(c, dtype=float if k == 3 else np.int64)
            for k,c in enumerate(zip(*items) if items else ([], [], [], []))]
    return schedule(legs, g, 451)


def test_days_are_not_deliveries_or_split_consumption():
    row = records([(2, 1, 455, 2.), (2, 1, 475, 6.), (2, 1, 455, 2.),
                   (2, 1, 457, 3.99), (1, 2, 453, 1.)])
    a, b = pack(1,1,2), pack(1,2,1)
    np.testing.assert_array_equal(row[0], [a,b])
    np.testing.assert_array_equal(mask_counts(row[1]), [0,2])
    np.testing.assert_allclose(row[2], [1.,13.99])
    assert lookup_days(row,b,501)["dates"] == [505,525]
    assert not qualified(row,3).size
    right = records([(2,1,455,5.),(2,1,457,5.)])
    matching = align(row,right)
    assert lookup_days(matching,b,451) == dict(dates=[455], volume=None)
    assert not qualified(matching,2).size
    assert calendar(TODAY[24],526)==[550]
    assert pack(29,9999,9998)>2**31


@pytest.mark.parametrize("row", [(1,1,451,4.), (1,2,450,4.), (1,2,476,2.),
                                 (N,0,451,1.), (1,2,451,np.nan), (1,2,451,0.)])
def test_bad_delivery_is_detected_before_aggregation(row):
    with pytest.raises(ValueError):
        records([row])


def ledger(sales):
    return np.array(sales, dtype=[("actor","i4"),("peer","i4"),("x","i4"),("y","i4")])


def test_sale_in_either_actor_order_is_not_merely_meeting():
    key = pack(5,2,3)
    bad = pack(4,2,3)
    extra = pack(5,3,2)
    witness = Contact(np.sort([key,bad,extra]))
    # First accepted sale of g5 by 2, then bought by 3. Reverse delivery next day.
    trades = {501:[(2,3,2,5),(2,3,2,5)],502:[(3,2,5,0)],503:[(2,3,5,8)],
              526:[(2,3,8,7)]}
    for t in range(501,551):
        witness.add(t,ledger(trades.get(t,[])))
    witness.finish()
    q = witness.lookup(np.array([key,bad,extra]))
    assert q["out"].tolist()==[[3,0,4],[0,0,0]]
    assert q["met"].tolist()==[[7,7,7],[1,1,1]]
    assert q["back"].tolist()==[[4,0,3],[0,0,0]]
    with pytest.raises(ValueError):
        witness.lookup(np.array([pack(1,2,3)]))
    with pytest.raises(ValueError):
        witness.add(551,ledger([]))


def test_unique_order_and_complete_interval_required():
    with pytest.raises(ValueError):
        Contact(np.array([1,1]))
    with pytest.raises(ValueError):
        Contact(np.array([2,1]))
    watch = Contact(np.array([1]))
    with pytest.raises(ValueError):
        watch.add(502,ledger([]))
    with pytest.raises(ValueError):
        watch.finish()


def lane(people):
    return records([(a,b,t,4.) for a,b in people for t in (451,452,453)])


def test_role_change_contact_loss_and_entry_are_not_conflated():
    start = [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12)]
    early = lane(start)
    third = lane([(1,2),(3,7),(13,14),(11,12)])
    fourth = lane([(1,2),(3,8),(13,14),(9,10)])
    watch = Contact(early[0])
    for tick in range(501,551):
        data = []
        if (tick-501)%25 < 3:
            data = [(1,2,0,1),(3,4,0,1),(5,6,2,0)]
            data += [(11,12,0,1)] if tick<=525 else [(9,10,0,1)]
        watch.add(tick,ledger(data))
    watch.finish()
    result = prospective([early,early,third,fourth],3,watch)
    assert (result["origin"],result["continued"],result["future"],result["entrants"])==(6,1,2,1)
    assert result["other_buyer"] == 1
    assert result["sender_continued"] == 2
    assert result["next"]==result["final"]==2
    assert result["later_only"]==1
    assert result["absent"]==1
    assert result["broken"]==3
    assert result["same_sale"]==2 and result["ongoing_contact"]==3
    assert result["contact_only"]==result["sale_only"]==1
    assert result["volume3"]==48.
    assert result["from_origin3"]==24.
    assert result["from_retained3"]==12.
    watch.sales["out"][:]=0
    with pytest.raises(ValueError):
        prospective([early,early,third,fourth],3,watch)


def test_zero_origin_is_no_observation_and_consensus_requires_same_dates():
    empty = records([])
    member = {k:empty for k in JOBS}
    early = {b:[[member,member]] for b in POLICIES}
    a = lane([(3,7)])
    late = {b:[[{k:a for k in JOBS},{k:a for k in JOBS}]] for b in POLICIES}
    watch = Contact(support(early))
    for tick in range(501,551):
        watch.add(tick,ledger([]))
    watch.finish()
    data=extend(early,late,watch)
    r=data["roles"]["onward"]["joint"]["3"]
    assert r["origin"]==r["continued"]==0 and r["entrants"]==1
    assert "volume4" not in r
    np.testing.assert_array_equal(present(np.array([]),a[0]),[False])
    late["fifo"][0][0]["onward"] = records([(3,7,t,10.) for t in (454,455,456)])
    assert not qualified(collect(late,"onward","joint",0),1).size


def test_list_membership_is_directional_and_tolerates_empty_slots():
    from scripts.price_relationships import listed
    table = np.array([[1,2], [0,-1], [-1,-1], [1,0]], np.int32)
    pairs = np.array([3,4,8,11,13,14])
    x,y = listed(pairs, table)
    assert x.tolist()==[False,True,False,False,True,False]
    assert y.tolist()==[True,True,True,False,False,False]
    for malformed in ((0,1),(2,2),(4,2),(-2,1)):
        table[0] = malformed
        with pytest.raises(ValueError):
            listed(pairs,table)


def test_relation_categories_distinguish_new_contact_reentry_and_never():
    from scripts.price_relationships import EVERY, by_presence
    first = np.uint64(1)
    final = np.uint64(1<<50)
    out = np.array([EVERY,EVERY ^ first,final,0,first], np.uint64)
    back = np.array([EVERY,first,first,0,first], np.uint64)
    record = dict(out=np.array([[1,1,1,0,0],[1,1,0,0,0]]),
                  met=np.array([[1,1,1,0,1],[1,1,1,0,0]]))
    rows = by_presence((out,back),record,np.array([True,False,False,False,False]))
    assert rows["kept_role"]["mutual_all_dates"]==1
    assert rows["sale_only"]["any_direction_all_dates"]==1
    assert rows["other_contact"]["t525"]["neither"]==1
    assert rows["other_contact"]["t500"]["buyer_only"]==1
    assert rows["other_contact"]["t550"]["seller_only"]==1
    assert rows["lapsed"]["total"]==2 and rows["lapsed"]["never"]==1
    assert rows["all"]["t500"]==dict(buyer_only=2,seller_only=0,mutual=2,neither=1)
    record["met"][0,0]=0
    with pytest.raises(ValueError):
        by_presence((out,back),record,np.array([True,False,False,False,False]))


def test_repeated_pair_with_different_goods_and_snapshot_date_checks(monkeypatch):
    from scripts import price_relationships as run
    monkeypatch.setattr(run,"N",4)
    monkeypatch.setattr(run,"SLOTS",2)
    keys = np.asarray([pack(3,0,2,4),pack(5,0,2,4)])
    watch = Contact(keys)
    table = np.full((4,2),-1,np.int32)
    with pytest.raises(ValueError):
        watch.availability(keys)
    with pytest.raises(ValueError):
        watch.snapshot(501,table)
    watch.snapshot(500,table)
    with pytest.raises(ValueError):
        watch.snapshot(500,table)
    for t in range(501,551):
        if t==501:
            table[2,0]=0
        if t==550:
            table[0,0]=2
        watch.add(t,ledger([]))
        watch.snapshot(t,table)
    watch.finish()
    directions=watch.availability(keys)
    assert directions[0].tolist()==[1<<50]*2
    assert directions[1].tolist()==[(1<<51)-2]*2
    with pytest.raises(ValueError):
        watch.availability(np.array([1]))
    with pytest.raises(ValueError):
        watch.snapshot(551,table)
