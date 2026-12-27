import numpy as np
import pytest

from scripts.price_feasibility import collect, describe


def sample(saved):
    before = np.array([3., 10., 11., 12., 20.])
    missed = np.array([0., 0., 0., .05, .3])
    return (dict(gap_time=before, covered_by_trade=np.asarray(saved), missed=missed > .01),
            10., np.array([1., 1., 2., 1., 1.]), np.array([1., 1., 1., 3., 2.]),
            np.array([False, False, False, True, False]), missed)


def test_opening_exposure_saved_by_trades_and_cuts():
    counts = {}
    for _ in range(2):
        collect(counts, *sample([2., 0., 3., 0., 4.]))
    r = describe(counts)
    assert r["all"]["totals"]["n"] == 10
    assert r["all"]["shares"]["exposed"] == .6
    assert r["all"]["shares"]["funded"] == .2
    assert r["all"]["rescued_among_exposed"] == pytest.approx(1/3)
    assert r["raised"]["shares"]["recovered"] == 1.
    assert r["kept"]["rescued_among_exposed"] is None
    assert r["last"]["shares"]["severe"] == 1.
    assert r["cut_after_failure"]["shares"]["missed"] == 1.
    assert r["cut_other"]["shares"]["displaced"] == .4


def test_reject_violations_and_keep_ambiguous_margins_separate():
    with pytest.raises(ValueError, match="but missed"):
        collect({}, *sample([0., 0., 3., 4., 4.]))
    with pytest.raises(ValueError, match="fully supplied"):
        collect({}, *sample([0., 0., 0., 0., 4.]))
    with pytest.raises(ValueError, match="coverage"):
        collect({}, *sample([4., 0., 3., 0., 4.]))
    rows = {}
    collect(rows, *sample([0., 0., 1.00001, 0., 4.]))
    assert rows["all"]["recovered"] == 0
    assert rows["all"]["still_short"] == 2
