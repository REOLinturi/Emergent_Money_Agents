from copy import deepcopy

import numpy as np
import pytest

from scripts.price_household_accounts import household, details


def example():
    base = np.array([[1.,4.]]*4, np.float32)
    target = np.array([[1.,4.],[1.,4.],[1.,40.],[1.,4.]], np.float32)
    stock = np.zeros_like(base,dtype=float)
    stock[0,1] = stock[1,1] = 4.
    stock[1,0] = .75
    direct = np.array([[.75,0.],[0.,0.],[0.,0.],[.5,0.]])
    pending = (target-stock-direct).astype(np.float32)
    return dict(base=base,target=target,from_stock=stock,direct=direct,pending=pending,
                speed=np.ones_like(base),budget=5.,min_lot=.5)


def test_same_leftover_only_disappears_after_a_purchase():
    e = example()
    original = deepcopy(e)
    plan,_,required,residual = household(**e)
    np.testing.assert_array_equal(residual[:,0],[.25,0.,0.,0.])
    np.testing.assert_array_equal(required,[.25,.25,5.,4.5])
    assert plan["proportional"][0,0]==.75 and plan["residual"][0,0]==1.
    assert plan["proportional"][1,0]==plan["proportional"][3,0]==1.
    for k in e:
        np.testing.assert_array_equal(e[k],original[k])


def test_affordable_base_before_elastic_extras():
    e = example()
    plan,worker,_,_ = household(**e)
    assert plan["proportional"][2,0]==plan["residual"][2,0]<.99
    np.testing.assert_array_equal(plan["baseline"][2],[1.,4.])
    assert worker["residual"]["limited"]==worker["baseline"]["limited"]==1


def test_hidden_deficit_distinct_from_insufficient_proportional_allocation():
    e = example()
    plan,_,required,residual = household(**e)
    booked = plan["proportional"]+residual
    d = details(e["base"],e["target"],e["from_stock"],e["direct"],e["speed"],
                plan,booked,required,residual,e["budget"])
    assert [r["person"] for r in d["records"]]==[0,2]
    assert d["hidden"]==d["hidden_cells"]==d["fixed_by_residual"]==1
    assert d["fixed_by_baseline"]==d["time_for_basics"]==2
    assert not d["records"][1]["hidden"]
    assert d["records"][0]["cells"][0]["unmade"]==.25


@pytest.mark.parametrize("key",["speed","base","target","pending","direct","from_stock"])
def test_invalid_personal_accounts_fail_closed(key):
    x = example()
    x[key][0,0] = np.nan
    with pytest.raises(ValueError):
        household(**x)
