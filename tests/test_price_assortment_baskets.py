import numpy as np
import pytest

from scripts.price_assortment_baskets import collect, decomposition


def test_all_purchases_complete_but_fixed_and_flexible_baskets_differ():
    row, full, comp = decomposition([1,1],[2,4],[3],[3],[2])
    np.testing.assert_array_equal(comp,[.25,.75])
    np.testing.assert_array_equal(full,[2])
    assert (row["factor"],row["mix"],row["unfilled"],row["volume_gap"]) == (.5,1.,0.,0.)


def test_same_volume_deficit_different_consequences():
    a, _, _ = decomposition([1,1],[2,4],[3],[2.75],[1.5])
    b, _, _ = decomposition([1,1],[2,4],[3],[2.75],[2.])
    assert a["volume_gap"] == b["volume_gap"] == .25
    assert a["unfilled"] == .5 and b["unfilled"] == 0.
    assert (a["over_20pct"],b["over_20pct"]) == (1.,0.)
    both = collect([a,b],2)
    assert both["unfilled"] == .25 and both["low"] == [2,0]


def test_level_includes_baseline_and_allow_no_individual_extras():
    row,full,comp = decomposition([1,4],[6,24],[1,2,3],[1,2,3],[1,2,3])
    np.testing.assert_allclose(full,[1,2,3])
    np.testing.assert_allclose(comp,[.2,.8])
    assert row["mean_mix"] == pytest.approx(0.)


def test_redistribution_does_not_remove_subsistence():
    row,full,_ = decomposition([1,4],[2,18],[1,3],[1,3],[1,1])
    np.testing.assert_array_equal(full,[1,1])
    assert row["factor"] == 0. and row["unfilled"] == 0.


@pytest.mark.parametrize("plan,needs,volume,fixed", [
    (1,[1,1],1,1), (2,[3,2],2,1), (2,[1,3],2,1.5), (1.01,[0,2.02],1.01,1),
    (2,[2,2],2,.9), (2,[2,2],2.1,2), (2,[2,2],2,float("nan"))])
def test_bad_unidentified_or_inconsistent_account_fails(plan,needs,volume,fixed):
    with pytest.raises((AssertionError,ValueError)):
        decomposition([1,1],needs,[plan],[volume],[fixed])
