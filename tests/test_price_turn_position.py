import numpy as np
import pytest

from scripts.price_turn_position import network, position, quintiles


def test_separate_innate_additive_effect_from_group():
    gifted = np.array([0, 0, 1, 0, 1, 1, 0, 1, 1, 1])[:, None]
    order = np.repeat(np.arange(5) * .25, 2)
    x = 1. + 2. * gifted[:, 0] + order
    values = np.stack((x, x + 1., x + 100.))
    panel = dict(mean=values, fixed=values, target=values, shortfall=values * 0.)
    r = position(panel, gifted, 1, 2)
    assert r["living"]["last_minus_first"] == pytest.approx(3.)
    assert r["living"]["adjusted_delta"] == pytest.approx(1.)
    assert r["living"]["raw"][0] == pytest.approx(1.5)
    assert r["living"]["days_higher"] == 2
    assert r["median_living"][-1] == pytest.approx(4.5)
    assert r["missed"]["days_lower"] == 0
    assert r["missed"]["days_higher"] == 0
    with pytest.raises(ValueError, match="separated"):
        position(panel, np.zeros_like(gifted), 1, 2)
    with pytest.raises(ValueError, match="window"):
        position(panel, gifted, 0, 1)


def test_timing_of_loss_and_threshold():
    gifted = np.tile([0, 1], 5)[:, None]
    t = np.ones((3, 10))
    gap = np.zeros_like(t)
    gap[:2, -2:] = [[.01, .02], [.20, .21]]
    r = position(dict(mean=t-gap, fixed=t-gap, target=t, shortfall=gap), gifted, 1, 2)
    assert r["missed"]["raw"][-1] == .75
    assert r["severe"]["raw"][-1] == .25
    assert r["living"]["days_lower"] == 2
    np.testing.assert_allclose(r["living"]["adjusted_delta"], -.11)
    assert r["basic"]["days_higher"] == 2


def test_directed_contacts_and_empty_slots():
    ids = np.array([[2, 1], [0, -1], [3, -1], [2, -1], [-1, -1]], dtype=np.int32)
    snap = network(ids)
    assert snap["known"] == [2, 1, 1, 1, 0]
    assert snap["earlier"] == [0, 1, 0, 1, 0]
    assert snap["later"] == [2, 0, 1, 0, 0]
    assert snap["reciprocal"] == [1, 1, 1, 1, 0]
    ids[0, 1] = 2
    with pytest.raises(ValueError, match="duplicate"):
        network(ids)
    ids[0, 1] = -2
    with pytest.raises(ValueError, match="slots"):
        network(ids)
    with pytest.raises(ValueError):
        quintiles(np.arange(8))
