import numpy as np
import pytest

from scripts.basket_order_capture import GOODS, screen, unpack
from scripts.basket_order_results import rule, measure, stats, two_quotes


def test_screen_requires_two_distinct_purchasable_needs():
    # Two offers for one need and one unfunded offer do not qualify.
    rows = np.array([[0,2,1,7,5,1,1,1,10,1,1], [0,5,1,8,5,1,1,1,5,1,1],
                     [0,8,3,7,5,1,1,1,2,1,1], [1,5,2,7,5,1,1,1,10,1,1],
                     [1,2,3,7,5,1,1,1,10,1,1]],float)
    actors,active = screen(rows)
    assert active == 2 and actors.tolist() == [1]


def test_ex_ante_signal_is_quantity_and_cost_sensitive():
    p = np.zeros((5,3,7))
    p[:,:,1:5] = [[2,0,3,3], [3,0,2,2], [2,1,3,4]]
    p[1,2,4] = 5.1
    p[2,2,3] = 2.
    a = np.ones((5,4))
    r = rule(p, 2*a, a, np.array([5,5,5,20,5]), np.ones(5),
             np.array([True,True,True,True,False]))
    np.testing.assert_array_equal(r["signal"], [True,False,False,False,False])
    np.testing.assert_array_equal(r["risk"][:4], [2.,2.,2.,0.])
    assert not r["exhausted"][3]


def test_no_mixing_reference_and_changed_baskets():
    dtype = [(k,"i4") for k in ("actor","peer","x","y")] + [("inventory",bool)] + [
        (k,float) for k in ("x_net","y_gross","x_gross","y_net")]
    t = np.array([(1,2,3,4,False,2,1,2,1)],dtype=dtype)
    raw = []
    for mode in range(4):
        raw.extend([1,mode,-1,0,0,0,0,1,10,2,2,3,4,2,1,2,1])
        w = np.zeros((GOODS,6))
        w[4,2] = 1.
        raw.extend(w.ravel())
    assert unpack(np.array(raw), np.array([1]), t)["got"][0,0,3] == 2.
    raw[13] = 3.
    with pytest.raises(AssertionError):
        unpack(np.array(raw), np.array([1]), t)


def test_larger_basket_can_lose_more_in_replacement_cost():
    h = np.zeros((1,4,10))
    h[:,:,2] = -1
    h[:,:,8] = 3.
    h[:,:,9] = [4.,2.,4.,4.]
    w = np.ones((1,4,GOODS,6))
    w[:,:,0,3] = 3.
    w[:,:,1,5] = .25
    got,pay = np.zeros((2,1,4,GOODS))
    got[0,1,0] = 2.
    pay[0,1,1] = 3.
    d = measure(dict(header=h,wallet=w,pivot=np.zeros((1,3,7)),second=np.zeros((1,3,7)),got=got,pay=pay),
                np.zeros((0,5)), np.zeros(0,dtype=[("actor",int)]),2039,380,
                dict(actors=[], indices=[]))
    assert d["net"][0,1] == 3.
    assert d["time"][0,1] == -10.
    out = stats(d,1,np.array([True]))
    assert out["wins"] == 1 and out["time_down"] == 1
    assert out["fixed"] == 1 and out["spare"] == 1.


def test_second_offer_can_reverse_preference():
    p = np.zeros((1,3,7))
    p[0,:,1:5] = [[2,0,3,3], [3,0,2,2], [2,1,3,4]]
    second = np.zeros_like(p)
    second[0,2,1:5] = [3,0,3,3]
    x = np.ones((1,4))
    net, time = two_quotes(p,second,2*x,x,x)
    np.testing.assert_array_equal(net, [[0,-1,2]])
    np.testing.assert_array_equal(time, [[0,0,-1]])
