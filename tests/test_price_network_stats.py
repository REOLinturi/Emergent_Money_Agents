import numpy as np
import pytest

from scripts.analyze_price_network import position,combine_edges
from scripts.price_network_stats import ranks,compare,distribution,factors,heldout,tails


def test_identical_values_not_ordered_by_id():
    a = np.ones(20)
    np.testing.assert_array_equal(ranks(a),np.full(20,.5))
    np.testing.assert_allclose(tails(a),.1)
    assert np.isclose(compare(a,a)["retained_top"],.1)
    assert compare(a,a)["spearman"] is None
    b = np.arange(20,dtype=float)
    b[:4] = 0.
    np.testing.assert_array_equal(tails(b)[:4],np.full(4,.5))
    assert compare(-b,b)["retained_top"]==0


def test_account_is_signed_by_construction():
    a = np.arange(20,dtype=float)-1
    assert distribution(a)["negative"]==.05
    assert distribution(a)["top"] is distribution(a)["gini"] is None
    assert distribution(a+1)["gini"]>0
    assert distribution(a*0)["gini"] is None


def test_crossed_table_knows_the_factor_that_changed():
    a = np.arange(10,dtype=float)
    for k,data in (("talent",[a,a,-a,-a]),("contact",[a,-a,a,-a]),
                   ("interaction",[a,-a,-a,a])):
        result = factors(data)
        assert np.isclose(result["shares"][k],1)
        assert np.isclose(sum(result["shares"].values()),1)
    assert factors([a]*4)["variance"]==0


def test_heldout_groups_and_inaccessible_future():
    a = np.arange(20,dtype=float)
    data = [(g,str(g),dict(none=a[:,None]*0.,signal=a[:,None]),a)
            for g in range(3)]
    p = heldout(data)
    for i,rec in p.items():
        assert rec["omitted"]==int(i)
        assert rec["levels"]["none"]["r2"]==0
        assert np.isclose(rec["levels"]["signal"]["r2"],1.)
    data[2] = (2,"2",data[2][2],-a)
    q = heldout(data)
    assert q["2"]["levels"]["signal"]["r2"] < -2.99
    with pytest.raises(ValueError):
        heldout(data[0:1])


def test_merge_counts_before_network_features_and_turn_adjustment():
    one,two = combine_edges([(np.array([3,5]),np.array([1.,2.])),(np.array([5,6]),np.array([4.,1.]))])
    np.testing.assert_array_equal(one,[3,5,6])
    np.testing.assert_array_equal(two,[1.,6.,1.])
    quintile = np.repeat(np.arange(5),10)
    cov = np.tile(np.arange(10),5) + quintile
    results = position(5*cov+quintile,cov[:,None])
    assert np.isclose(results["adjusted"],4.)
    assert results["raw"]==24
