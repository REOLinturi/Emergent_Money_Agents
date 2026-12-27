import numpy as np

from scripts.last_reserve import GOODS, SIZE, evaluate, opportunities, room, select, carry, overlap, warning, combined
from scripts.reserve_capture import gate, last
from scripts.reserve_results import features


def test_last_means_not_spendable_not_empty():
    t = np.array([(1.,), (1.,)], dtype=[("y_gross", float)])
    m = np.zeros((2, 5))
    m[:, 3] = 4.
    m[:, 1] = [6., 6.01]
    np.testing.assert_array_equal(last(t, m), [True, False])
    assert gate(2**24) == 2**24


def test_pick_cheapest_by_gross_outlay_not_volume_or_future():
    r = np.zeros((3, 12))
    r[:, 0] = [3., 3., 7.]
    r[:, 3] = [4., 1., 2.]
    r[:, 6] = [1., 5., 1.]
    ix, alt = select(r)
    np.testing.assert_array_equal(ix, [3, 7])
    np.testing.assert_array_equal(alt[:, 3], [4, 2])


def test_later_payment_must_still_clear():
    t = np.array([(1, 0, False, 6., 2.), (1, 0, False, 2., 2.), (1, 0, True, 2., 2.)],
                 dtype=[("actor", int), ("y", int), ("inventory", bool), ("y_gross", float), ("x_net",float)])
    m = np.zeros((3, 5))
    m[:, 1] = [11., 9., 7.]
    m[:, 3] = 4.
    for consumer, expected in [(True, 3.), (False, 1.)]:
        np.testing.assert_allclose(room(t, m, np.array([0]), np.array([GOODS]), consumer), expected-1/3)


def test_seller_conflict_and_no_future_information_in_warning():
    t = np.array([(0, 3, 5, 1, False), (0, 7, 5, 2, False)],
                 dtype=[("actor",int), ("peer",int), ("x",int), ("y",int), ("inventory",bool)])
    d = {k:np.array([v]) for k,v in dict(i=0, a=0, x=5, y=1, z=2, peer=3, other=7,
                                          inv=False, replace=True, premium=.1, uy=1.).items()}
    day = dict(t=t, meta=np.array([[0, 10.]]), pre=np.array([[0, 6, 8, 1, 3, 1, 1, 1, 10, 2, 1.]]))
    bid = np.full((1, GOODS), 2.)
    assert overlap(t, d, True)[0] and warning(day, d, bid)[0]
    t[1] = (0, 6, 8, 1, False)
    assert not overlap(t, d, True)[0] and warning(day, d, bid)[0]
    day["pre"] = np.vstack((day["pre"], [0, 8, 8, 2, 3, 1, 1, 1, 10, 2, 1.]))
    assert not warning(day, d, bid)[0]


def test_no_strict_gain_if_another_payment_exists():
    rows = np.array([[0, 10, 4, 1, 3, 1, 1, 1, 2, 2, 1],
                     [0, 12, 4, 3, 9, 1, 1, 1, 6, 2, 1]], float)
    assert len(opportunities({"rows": rows})) == 0
    assert len(opportunities({"rows": rows[:1]})) == 1


def test_exclude_original_partners_and_debit_good_charge_premium_once():
    rows = np.array([[0, 10, 4, 1, 4, 1, 1, 1, 2, 2, 1],
                     [0, 11, 4, 1, 4, 1, 1, 1, 2, 2, 1],
                     [0, 12, 2, 1, 4, 1, 1, 1, 2, 2, 1],
                     [0, 13, 5, 1, 2, 1, 1, 1, 2, 2, 1]], float)
    d = {k:np.array([v]) for k,v in dict(a=0, x=3, y=1, z=2, peer=10, other=11, uy=1.,
                                          uz=2., time_y=1., time_z=1., premium=2.).items()}
    bid = np.full((1, GOODS), 2.)
    for n, ok in [(3, True), (4, True), (4, False)]:
        evaluate(rows[:n], d, np.array([4.]), np.array([3.]), np.array([ok]), bid, bid, 1)
        assert d["open1"][0] == (n == 4 and ok)
        assert not d["win1"][0]
    assert d["net1"][0] == -2.


def test_spoilage_cliff_can_reverse_increment():
    day = dict(closed=np.full(SIZE, 20.), limit=np.full(SIZE, 10.),
               floor=np.ones(SIZE), spoilage=np.zeros(SIZE))
    assert carry(day, np.array([3]), np.array([.1]))[0] < 0.


def test_features_exclude_identity_rare_flag_and_outcome():
    x = {k:np.ones(2) for k in ("qty","floor","premium","relative","value","cover","role",
                                "same_peer","Ay","Az","Py","Pz","Ky","Kz","today")}
    x.update(y=np.array([0,29]), win1=np.array([True,False]), seed=np.array([2039,2053]))
    a, b = features(x, "local")
    np.testing.assert_array_equal(a, b)


def test_combining_two_adjacent_orders_charges_only_incremental_cost():
    t = np.array([(0,3,5,1,False,2.,4.), (0,7,5,2,False,3.,9.)],
                 dtype=[("actor",int), ("peer",int), ("x",int), ("y",int), ("inventory",bool),
                        ("x_net",float), ("y_gross",float)])
    d = {k:np.array([v]) for k,v in dict(i=0, a=0, x=5, y=1, z=2, peer=3, other=7, inv=False,
                                          replace=True, qty=4., debit=6., uy=1., uz=1.,
                                          time_y=1., time_z=1.).items()}
    bid = np.full((1, GOODS), 3.)
    day = dict(t=t, meta=np.zeros((2,5)), efficiency=bid,
               strict=np.array([[0, 6, 8, 1, 3, 1, 1, 1, 2, 2, 1.]]))
    combined(day, d, bid, np.array([5.]))
    assert d["combined_exact"][0] and d["combined_win"][0]
    np.testing.assert_allclose(d["combined_net"], [2*(3.-1/3)-2.])
    combined(day, d, bid, np.array([5.001]))
    assert not d["combined"][0]
