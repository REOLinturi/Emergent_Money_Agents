"""Directional and accounting tests for the publication-boundary probe."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.price_clock_basket import (BRANCHES, EXTRA, PAIRS, PANELS, contrast,
                                        summarize, threshold_changes, windows)


def fixture():
    # Both goods change, but a merchant measures capacity against the shelf.
    return SimpleNamespace(
        base_need=np.full((2,2), 5, np.float32), stock=np.array([[8., 7.], [8., 7.]]),
        stock_limit=np.full((2,2), 9, np.float32), role=np.zeros((2,2), int),
        needs_level=np.array([2., 1.], np.float32))


def test_boundary_and_merchant():
    s = fixture()
    x = np.array([1.,4.],np.float32)
    y = np.array([2.,3.],np.float32)
    stat = threshold_changes(s,x,y)
    assert stat["supply_close"] == stat["accept_close"] == 1
    assert stat["supply_open"] == stat["accept_open"] == 0
    assert stat["above_base"] == 1
    assert stat["cells"] == 4
    assert stat["relative_l1"] == pytest.approx(.4)
    s.role[0,1] = 11
    stat = threshold_changes(s,y,x)
    assert stat["supply_open"] == 1
    assert stat["accept_open"] == 0
    for invalid in [np.zeros(2,np.float32), x.astype(float), x[:1]]:
        with pytest.raises(ValueError):
            threshold_changes(s,x,invalid)


def test_paired_half_gap():
    assert contrast(dict(control=7,pulse=5,mature=-3)) == dict(mature=5,pulse=1,net=4)
    with pytest.raises(ValueError):
        contrast(dict(control=0,pulse=5))


def test_separate_windows_and_personal_levels():
    common = np.full((100,10),2.)
    a = {name:{k:common.copy() for k in PANELS} for name in BRANCHES}
    b = {name:{k:common.copy() for k in PANELS+EXTRA} for name in BRANCHES}
    b["mature"]["living"][50:,5:] += 1
    a["pulse"]["living"][49,:5] += 2
    doc = windows(a,b)
    assert doc["451_500"]["normal"]["living"]["units"]["net"] == 0
    assert doc["451_500"]["fixed_supplement"]["living"]["units"]["net"] == .5
    assert doc["411_450"]["normal"]["living"]["units"]["net"] == pytest.approx(.025)
    assert doc["411_450"]["fixed_supplement"]["living"]["units"]["net"] == 0
    out = summarize({key:doc for key,_ in PAIRS})
    result = out["451_500"]
    assert result["living"]["units"]["net"]["normal_minus_pinned"]["mean"] == -.5
    assert result["living"]["rank"]["net"]["pinned"]["mean"] == pytest.approx(25.)
    assert "normal" not in result["inventory"]["units"]["mature"]
    with pytest.raises(ValueError):
        summarize({2129:doc})
