from copy import deepcopy

import numpy as np
import pytest

from scripts import price_sourcing_scale as s


def prior():
    rows = [dict(cycle=t, products=dict(effective=[t-425, 3., 1.])) for t in range(426, 451)]
    state = dict(period=450, products=[
        dict(good=i, kind="makers", count=100*i, expected=float(i), mean=i*.8)
        for i in reversed(range(3))])
    return rows, state


def trial():
    fields = [dict(sources=n, sources_left=b, buyers=3, buyers_left=i)
              for i, (n, b) in enumerate([(0, 0), (3, 0), (8, 2)])]
    return [dict(onward={"joint": {"3": item}}) for item in fields]


def test_daily_effective_counts_are_averaged_and_matched_by_product_id():
    rows, state = prior()
    state["products"].append(dict(kind="retailers", good=1))
    v = s.exposures(rows, state, 3)
    assert v[0] == dict(good=0, effective=13., offers=0, contacts=0., random=0.)
    assert v[2]["contacts"] == 1.6 and v[2]["effective"] == 1.


@pytest.mark.parametrize("bad", ["period", "dateline", "effective", "count", "expected", "duplicate"])
def test_invalid_or_leaking_information_rejected(bad):
    rows, snap = prior()
    if bad == "period":
        snap["period"] = 451
    if bad == "dateline":
        rows[-1]["cycle"] = 451
    if bad == "effective":
        rows[0]["products"]["effective"][0] = np.inf
    if bad in ("count", "expected"):
        snap["products"][0][bad] = 9
    if bad == "duplicate":
        snap["products"][1]["good"] = 0
    with pytest.raises(ValueError):
        s.exposures(rows, snap, 3)


def test_absent_base_is_not_a_zero_and_diff_is_computed_before_filtering():
    data = s.observations(s.exposures(*prior(), 3), trial(), "joint", 3)
    assert data[0]["sources_rate"] is None
    assert data[1]["sources_rate"] == 0.
    larger = deepcopy(data)
    larger[0]["sources_rate"] = 1.
    larger[1]["sources_rate"] = .1
    larger[2]["contacts"] = .6
    larger[2]["effective"] = 3.
    larger.append(dict(good=3, sources_rate=1.))
    ids, x, y = s.design(larger, "sources", data)
    assert ids == [1, 2]
    np.testing.assert_allclose(x["size"], np.log([2., 3.]))
    np.testing.assert_allclose(x["contacts"], [0., np.log(2.6/1.6)])
    np.testing.assert_allclose(x["effective"], [0., -np.log(2.)])
    np.testing.assert_allclose(x["advantage"], -x["contacts"])
    np.testing.assert_allclose(y, [.1, 0.])
    with pytest.raises(ValueError):
        s.design(larger, "sources", data[::-1])


def test_pair_counts_and_case_size():
    states = s.exposures(*prior(), 3)
    wrong = trial()
    wrong[1]["onward"]["joint"]["3"]["buyers_left"] = 4
    with pytest.raises(ValueError):
        s.observations(states, wrong, "joint", 3)
    with pytest.raises(ValueError):
        s.observations(states, trial()[1:], "joint", 3)


def test_zero_base_for_every_product_cannot_score():
    data = s.observations(s.exposures(*prior(), 3), trial(), "joint", 3)
    for r in data:
        r["sources_rate"] = None
    empty = s.design(data, "sources")
    est = s.evaluate(empty, empty)
    assert est["n"] == 0 and est["scores"] == {} and est["mean"] is None


def test_ties_do_not_imply_a_direction_or_fake_precision():
    a = s.direction(np.array([2., 0., 1., -1.]), np.array([3., 2., 0., 1.]))
    assert (a["same"], a["opposite"], a["tied"], a["tied_y"]) == (1, 1, 2, 1)
    assert s.direction(np.ones(4), np.arange(4.))["rho"] is None


def test_transfer_uses_other_seed_and_is_not_clipped():
    v = np.arange(8.)
    a = {k: v**2 for k in (*s.COLUMNS, "advantage")}
    a["size"] = v
    b = {k: x[:2] for k, x in a.items()}
    y = v-.5
    p = s.predictions(a, y, b)
    assert p["mean"][0] == pytest.approx(y.mean())
    assert p["need"][0] == pytest.approx(-.5)
    assert "selection" not in p  # aliased, not two independent explanatory variables
    out = s.evaluate((list(range(len(v))), a, y), ([0, 1], b, np.array([-.5, .5])))
    assert out["scores"]["mean"]["mae"] == pytest.approx(3.)
    assert out["scores"]["need"]["mae"] == pytest.approx(0.)
    assert out["scores"]["zero"]["rmse"] == pytest.approx(.5)
    assert out["training"] == 8 and out["n"] == 2
