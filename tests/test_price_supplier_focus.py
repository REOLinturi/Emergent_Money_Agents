from types import SimpleNamespace

import numpy as np
import pytest

from scripts.price_supplier_focus import CATEGORIES, choose, opening_turn, verify_made

F = np.float32
C = SimpleNamespace(switch_time=1., price_hike=1.05, stock_limit_multiplier=3.,
                    small_needs_increase=1.1, cycle_time_budget=20., initial_efficiency=1.)


def decision(speed, asks, space, time, stock=None, paid=None, talent=None):
    n = len(speed)
    if stock is None:
        stock = [0.]*n
    if paid is None:
        paid = [0]*n
    if talent is None:
        talent=[1]*n
    shelves = np.array([stock],float)
    data = dict(efficiency=np.array([speed],F),sales_price=np.array([asks],F),
                stock_limit=(shelves+np.array([space])).astype(F))
    p = dict(before=shelves, cash=np.array([time],F), purchases=np.array([paid]))
    return choose(C,data,np.array([talent],F),np.ones((1,n),F),p)


def labels(d):
    return [CATEGORIES[i] for i in d["tag"][0]]


def test_ties_prefer_last_stock_caps_and_charge_switch():
    m = decision([2.,2.,2.],[1.,1.,1.],[100,100,6],10)
    assert labels(m)==["lost_priority","limited_time","limited_space"]
    np.testing.assert_array_equal(m["first"],[[False,False,True]])
    np.testing.assert_array_equal(m["exact"],[[0.,12.,6.]])
    assert m["remaining"][0]==0.
    m = decision([2.],[1.],[6.],3)
    assert labels(m)==["limited_space"]
    assert m["remaining"][0]==-1.


def test_reserve_exception_and_price_hike_do_not_override_score():
    m = decision([2.,2.,2.,2.,2.],[.49,.4,.4,.5,.5],[12]*5,10,
                 stock=[0,5,5,0,0],paid=[0,0,1,1,1],talent=[1,1,1,1,0])
    assert labels(m)==["low_ask","low_ask","low_ask","limited_space","other_skill"]
    np.testing.assert_array_equal(m["gate"],[[True,True,False,True,True]])
    assert m["score"][0,3]==0.
    assert m["remaining"][0]==3.


@pytest.mark.parametrize("time,room,code",[(.999,1.1,"no_time"),(1.,1.,"no_room"),
                                            (1.,1.1,"limited_space")])
def test_time_and_capacity_are_distinct(time,room,code):
    m = decision([2.],[1.],[room],time)
    assert labels(m)==[code]


def test_only_earlier_partners_and_current_needs_affect_shelf():
    t = np.array([(0,1,0,1,1.,2.,1.5,2.5,False),
                  (1,0,1,0,3.,2.,4.,2.5,False),
                  (1,0,1,0,2.,2.,2.5,2.5,True),
                  (2,1,1,0,1.,3.,1.5,3.5,False)],
                 dtype=[("actor","i4"),("peer","i4"),("x","i4"),("y","i4"),
                        ("x_net","f8"),("y_net","f8"),("x_gross","f8"),("y_gross","f8"),
                        ("inventory","?")])
    pre = dict(stock=np.array([[0,40],[9,0],[20,0]],float),efficiency=np.ones((3,2),F),
               purchase_times=np.array([[1,0],[0,2],[0,0]]),period_time_debt=np.array([0.,-2.,0.],F))
    s = SimpleNamespace(base_need=np.array([[1,1],[1,5],[1,1]],F),needs_level=np.ones(3,F),
                        market=SimpleNamespace(previous_elastic_need=np.ones(2,F)),need=np.zeros((3,2),F))
    x = opening_turn(C,pre,s,t)
    np.testing.assert_array_equal(x["before"],[[0,36.5],[4.,0.],[15.5,0.]])
    np.testing.assert_array_equal(x["purchases"],[[2,0],[0,4],[0,1]])
    np.testing.assert_array_equal(x["sent"],[[0.,9.],[6.5,1.5],[3.5,0.]])
    np.testing.assert_array_equal(x["cash"],[20.,19.,20.])


def test_wrong_product_or_spare_work_cannot_pass_verification():
    plan = dict(own=np.array([[1.,2.]],F))
    state = SimpleNamespace(talent_mask=np.array([[1.,0.]],F),
                            time_remaining=np.array([2.],F),produced_this_period=np.array([[6.,5.]],F))
    choice = dict(exact=np.array([[5.,0.]],F),remaining=np.array([5.],F))
    verify_made(state,plan,choice,C)
    state.produced_this_period[0,0]+=1.
    with pytest.raises(AssertionError):
        verify_made(state,plan,choice,C)
    state.produced_this_period[0,0]-=1.
    state.produced_this_period[0,1]-=1.
    with pytest.raises(AssertionError):
        verify_made(state,plan,choice,C)


def test_available_time_and_storage_are_not_proof_of_profitable_production():
    x = decision([2.],[.49],[60.],20.)
    assert x["gate"][0,0] and x["score"][0,0] < 0.
    assert x["remaining"][0]==20. and x["shelf"][0,0]==40.
    assert labels(x)==["low_ask"] and x["exact"][0,0]==0.
    y = decision([2.],[.50],[60.],20.)
    assert y["exact"][0,0]==40.
    assert y["remaining"][0]==0.


@pytest.mark.parametrize("cause",["invalid_order","missing"])
def test_failed_upper_bound_or_mutable_ex_ante_leader_is_rejected(cause):
    from scripts.price_supplier_focus import collapse

    row = dict(agent=np.array([1]),talented=np.array([True]))
    for key in ("time_share", "stock_time", "bid_time", "own_time",
                "actual_capacity", "eligible_capacity", "shelf_capacity",
                "free_capacity","capacity"):
        row[key]=np.zeros(1)
    for k in CATEGORIES:
        row["cause_"+k]=np.array([k=="no_time"])
    assert collapse([dict(earlier=row)])["earlier"][0]["most_frequent"]==1.
    later=dict(row)
    if cause=="invalid_order":
        later["eligible_capacity"]=np.ones(1)
    else:
        later["agent"]=np.array([2])
    with pytest.raises(ValueError):
        collapse([dict(earlier=row),dict(earlier=later)])
