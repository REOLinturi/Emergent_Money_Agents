import numpy as np
import pytest

from scripts import price_supplier_switch as s


def days(ids, mask=7):
    n = len(ids)
    return np.array(ids, dtype=np.int64), np.full(n, mask, np.uint32), np.ones(n)


def schedule(edges, actors, later=False):
    a = dict(onward=days(edges), received=days(actors), delivered=days(actors))
    if later:
        a.update(own=days([]), direct=days([]))
    return a


def contact(ids):
    n = len(ids)
    return dict(ids=np.array(ids, np.int64), available=np.full((2,n), s.EVERY),
                out=np.full((2,n), 7, np.uint32), back=np.zeros((2,n),np.uint32),
                met=np.full((2,n), 7, np.uint32))


def example():
    a = schedule([40,41,52,63,70], [4,5,6,7,8,9])
    b = schedule([40,53,71,82,91], [4,5,6,7,8,9], True)
    b["own"] = days([41,63])
    b["direct"] = days([41,70])
    dates = [a,a,b,b]
    c = contact([4,7,14,25,36])
    ref = dict(origin=6, future=6, continued=6, same_supplier=1, sources=5, sources_left=1)
    return dates, c, ref


def test_two_suppliers_one_stays_and_the_lost_link_can_still_send_consumption_goods():
    dates, contact, ref = example()
    r = s.record(0, dates, contact, 3, ref, 10)
    assert (r["same"], r["different"], r["no_longer_regular"], r["newly_regular"]) == (1,2,1,2)
    assert (r["links"], r["kept"], r["lost"], r["both_switched"]) == (5,1,4,3)
    assert r["only_maker"] == 1 and r["only_intermediary"] == r["neither"] == 0
    assert (r["own"], r["direct"], r["shorter"], r["both_short"]) == (2,2,3,1)
    assert r["same_product"] == r["listed_and_sold"] == 4


def test_absent_trades_and_other_product_are_different_from_repeat_delivery():
    dates, c, ref = example()
    c["out"][:,3] = 0
    c["met"][:,3] = 0
    c["available"][:,3] = 0
    dates[2]["own"] = days([41])
    c["out"][:,4] = 0
    r = s.record(0, dates, c, 3, ref, 10)
    assert (r["absent"],r["trade_gap"],r["never_listed"],r["different_trade"]) == (1,1,1,1)
    assert r["listed_and_traded"] == 3 and r["listed_and_sold"] == 2


def test_weak_links_do_not_grow_into_permanent_supplier_by_accident():
    a = schedule([40], [4])
    b = schedule([40], [4], True)
    b["onward"] = days([40], mask=1)
    ref = dict(origin=1, future=1, continued=1, same_supplier=0, sources=1, sources_left=0)
    z = s.record(0, [a,a,b,b], contact([4]), 3, ref, 10)
    assert z["moved_less"] == z["no_longer_regular"] == z["neither"] == 1
    assert z["same"] == z["different"] == 0


def test_receipts_and_deliveries_must_both_repeat_to_hold_the_role():
    a = schedule([40], [4])
    b = schedule([40], [4], True)
    b["delivered"] = days([4], 1)
    r = s.record(0, [a,a,b,b], contact([4]), 3, dict(
        origin=1, future=0, continued=0, same_supplier=0, sources=1, sources_left=1), 10)
    assert r["kept"] == r["exits"] == r["stopped_regular"] == 1 and r["retained"] == 0


@pytest.mark.parametrize("flag", ["calendar", "missing", "no_sale", "unseen", "counts", "not_received"])
def test_failed_reconciliations_raise(flag):
    periods, seen, control = example()
    if flag == "calendar":
        periods = periods[:3]
    if flag == "missing":
        seen["ids"] = seen["ids"][:-1]
    if flag == "no_sale":
        seen["out"][0,0] = 0
    if flag == "unseen":
        seen["met"][0,0] = 0
    if flag == "counts":
        control["sources"] += 1
    if flag == "not_received":
        periods[0]["received"] = days([5,6])
    with pytest.raises(ValueError):
        s.record(0, periods, seen, 3, control, 10)


def test_one_missing_date_is_not_continuous(tmp_path):
    z = contact([4,6])
    z["available"][:,0] = s.EVERY-1
    p = tmp_path/"data.npz"
    np.savez(p,**z)
    w = s.contacts(p)
    dates = [schedule([],[],True)]*2
    r = s.outcomes(0, np.array([40,60]), np.array([],np.int64), dates, w, 3, 10)
    assert r["listed"] == r["reciprocal"] == 1
    assert r["neither"] == 2
    z["available"][:,0] = 1<<51
    np.savez(p,**z)
    with pytest.raises(ValueError):
        s.contacts(p)


def test_empty_cohort_is_valid():
    a, b = schedule([],[]), schedule([],[],True)
    ref = dict(origin=0, future=0, continued=0, same_supplier=0, sources=0, sources_left=0)
    assert not any(s.record(0,[a,a,b,b],contact([]),3,ref,10).values())


def test_count_later_relations_independently_with_nonoverlapping_days(tmp_path):
    for book, path in zip(s.POLICIES, s.files(tmp_path, 0, True), strict=True):
        x = {}
        for p in (0,1):
            x[f"{p}_onward_ids"] = np.array([4,8,9,10+p])
            d = 14 if book == "lifo" and p == 1 else 7
            x[f"{p}_onward_mask"] = np.array([d,31,p+1,31], dtype=np.uint32)
        np.savez(path, **x)
    assert s.recount_followup(tmp_path, 0) == dict(fifo_3=2, lifo_3=2, joint_3=1,
                                                     joint_1=3, joint_5=1)


def test_only_the_people_with_prior_regular_suppliers_enter_exit_reasons():
    first = np.arange(2, 10)
    before = np.arange(2, 9)*10
    a = dict(received=days([2,4,5,6]), delivered=days([2,3,5,6]))
    b = dict(received=days([2,4,6,7]), delivered=days([2,3,6,7]))
    b["delivered"][1][2] = 1
    r = s.interrupted(first,before,[a,b],3,10)
    # 2 stays; 3 and 4 lose opposite conditions, 5 and 7 qualify once, 6 loses a day, 8 absent.
    assert r == dict(inbound_missing=1, outbound_missing=2, both_missing=3,
                     early_only=2, late_only=1, neither_period=3,
                     both_weak=1, some_weak=3, no_days=1)
    assert s.interrupted(first,before,[a,b],1,10)["both_weak"] == 0
    assert not any(s.interrupted(first, np.array([], np.int64), [a,b],3,10).values())
