from copy import deepcopy

import numpy as np
import pytest

from scripts.price_pause_comparison import separation, transition


def test_separate_products_in_same_person():
    x = np.arange(10,dtype=float)+5
    y = x.copy()
    y[0] += 3.
    y[1] -= 2.
    z = x.copy()
    z[0] -= 1.
    z[1] += 1.
    q = transition(dict(living=x,fixed=x),dict(living=y,fixed=z))
    r = q["changes"]["all"]
    assert r["less_more"] == r["more_less"] == .1
    assert r["lost_both"] == r["both"] == 0.
    assert q["changes"]["bottom"]["large_gain"] == 1.
    assert q["changes"]["top"]["large_gain"] == 0.
    with pytest.raises(ValueError,match="balanced"):
        transition(dict(living=x,fixed=x),dict(living=y,fixed=z[:-1]))


def test_equal_tails_and_no_artificial_change():
    x = np.ones(10)
    y = x.copy()
    y[0] += .2
    q = transition(dict(living=x,fixed=x),dict(living=y,fixed=x))["changes"]
    for row in q.values():
        assert row["large_gain"] == pytest.approx(.1)
        assert row["fixed"] == row["less_more"] == row["more_less"] == 0.


def test_distinct_first_price_and_settlement_difference():
    cols = {f"{k}_{j}":0 for k in ("attempts", "settlements", "published") for j in range(4)}
    left = [dict(cycle=i, decisions=cols.copy(), metrics={}) for i in range(1,6)]
    other = deepcopy(left)
    other[0]["decisions"]["published_3"] = 1
    other[2]["decisions"]["attempts_0"] = 3
    other[3]["metrics"] = {"x":4}
    d = separation(left,other)
    assert d == dict(published=1, attempts=3, settlements=None, metrics=4)
    for wrong in (other[:-1],other[::-1]):
        with pytest.raises(ValueError,match="decision"):
            separation(left,wrong)
