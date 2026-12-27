"""Signed calendar effects, serial order and controls for personal adoption timing."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.price_clock_adoption import (apply_calendar, BRANCHES, difference, evaluate,
                                          FIELDS, FIELDS_TO_COMPARE, MODES, PAIRS, report)


def clock(t):
    m = SimpleNamespace(elastic_need=np.array([2.,3.], np.float32),
                        previous_elastic_need=np.array([2.,3.], np.float32))
    return SimpleNamespace(cycle=t-1, state=SimpleNamespace(market=m),
                           config=SimpleNamespace(goods=2,population=4))


def test_calendar_matches_previous_and_own_cycle():
    path = np.repeat(np.array([[2.,3.]],np.float32),100,axis=0)
    path[1] = [3.,2.]
    e = clock(401)
    original = apply_calendar(e,401,path,True)
    assert not e._price_clock_adopt
    e.cycle = 401
    adopted = apply_calendar(e,402,path,True)
    np.testing.assert_array_equal(adopted,path[1])
    assert e._price_clock_adopt
    e.state.market.elastic_need[0]=1.
    np.testing.assert_array_equal(adopted,path[1])
    np.testing.assert_array_equal(original,path[0])
    with pytest.raises(ValueError):
        apply_calendar(e,403,path,True)
    e.cycle = 402
    with pytest.raises(AssertionError):
        apply_calendar(e,403,path,True)
    with pytest.raises(ValueError):
        apply_calendar(e,403,path[:2],True)


def test_divergence_uses_actual_position_in_schedule():
    left = np.zeros((2,len(FIELDS)),float)
    left[:,0] = 3
    left[:,2] = 0
    right = left.copy()
    assert difference(left,right,2,4) is None
    right[1,2] = 2
    sample = difference(left,right,2,4)
    assert sample["index"]==1 and sample["shared"]["waiting"] and not sample["adopted"]["waiting"]
    assert sample["shared"]["actor_turn"]==1
    assert difference(left,left[:1],2,4)["adopted"] is None
    assert not difference(left,left[:1],0,4)["shared"]["waiting"]


def test_window_specific_paired_effect():
    x = np.ones((100, 10))
    groups = {mode:{b:{k:x.copy() for k in FIELDS_TO_COMPARE} for b in BRANCHES} for mode in MODES}
    groups["common"]["pulse"]["living"][50:,:5] += .5
    groups["common"]["mature"]["living"][50:,5:] += .5
    groups["adopt_common"]["mature"]["active"][49,5:] += 1
    d = evaluate(groups)
    result = report({k:d for k,_ in PAIRS})
    assert result["451_500"]["living"]["units"]["net"]["common_minus_adopt_common"]["mean"]==.5
    assert result["451_500"]["living"]["rank"]["net"]["original"]["mean"] == 0.
    assert result["411_450"]["active"]["units"]["net"]["adopt_common"]["mean"]==pytest.approx(.0125)
    assert result["451_500"]["active"]["units"]["net"]["adopt_common"]["mean"]==0.
    with pytest.raises(ValueError):
        report({2129:d})
