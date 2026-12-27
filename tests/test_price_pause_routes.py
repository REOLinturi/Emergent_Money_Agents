from copy import deepcopy

import numpy as np
import pytest

from scripts.price_pause_routes import SEEDS, decompose, gate


def test_mix_alone_does_not_change_within_product_routes():
    r = decompose([.2, .8], [.2, .8], [3, 1], [1, 3])
    assert r["mix"] == pytest.approx(.3)
    assert r["within"] == 0
    assert (r["up"], r["down"]) == (0, 0)


def test_same_composition_with_opposing_changes():
    r = decompose([.2, .8], [.3, .7], [3, 1], [6, 2])
    assert r["within"] == pytest.approx(.05)
    assert r["mix"] == 0
    assert r["after"] - r["before"] == pytest.approx(r["within"])
    assert (r["up"], r["down"]) == (1, 1)


def test_decomposition_is_symmetric_even_when_both_parts_move():
    x, y = [.31, .75], [.59, .08]
    a, b = [1., 4.], [7., 8.]
    forward, reverse = decompose(x, y, a, b), decompose(y, x, b, a)
    assert abs(forward["within"]) > 0 and abs(forward["mix"]) > 0
    for name in ("change", "within", "mix"):
        assert forward[name] == pytest.approx(-reverse[name])
    assert (forward["within"] + forward["mix"]) == pytest.approx(
        np.average(y, weights=b) - np.average(x, weights=a))


@pytest.mark.parametrize("weight", ([1., 0.], [-1., 1.], [np.nan, 3.], [2.], []))
def test_no_missing_or_different_products(weight):
    with pytest.raises(ValueError):
        decompose([.5, .5], [.5, .6], [1., 1.], weight)


def test_check_requires_paired_direction_not_just_separation_of_endpoints():
    def case(level, gini):
        return {"stats": {"summary": {"401-500": {
            "living_standard_median": level, "living_standard_gini": gini}}}}

    obs = {"results": {str(s): {"cases": {"A": case(20., .2), "P": case(21.5, .23),
                                          "V": case(23., .26)}} for s in SEEDS}}
    assert not any(v["check"] for v in gate(obs).values())
    changed = deepcopy(obs)
    for s, m in zip(SEEDS, (16., 24.), strict=True):
        changed["results"][str(s)]["cases"]["P"] = case(m, .31)
    tests = gate(changed)
    assert not tests["AP_living_standard_median"]["check"]
    assert tests["AP_living_standard_gini"]["check"]
    for s in SEEDS:
        changed["results"][str(s)]["cases"]["P"] = case(17., .15)
    assert gate(changed)["AP_living_standard_median"]["check"]


def test_single_product_weights_cancel():
    d = decompose([.91], [.83], [7.], [300.])
    assert d["mix"] == 0
    assert d["within"] == pytest.approx(-.08)
    assert d["down"] == 1
