from dataclasses import replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields
from emergent_money.engine import SimulationEngine
from scripts.equal_cost import FIELDS, available, expand, funded, options, pairs, purse, waste
from scripts.equal_results import policies
from scripts.equal_transparency import sensitivity
from scripts.run_inventory_pairs import research_config
from scripts.trace_inventory_circulation import TRADE


def test_equal_cost_same_payment_role_and_capacity_not_future_ranking():
    t = np.array([(1, 2, 1, False, 3, 4, 10, 11, 6., 4., 7., 5.)], dtype=TRADE)
    r = np.zeros((7, len(FIELDS)))
    for k, v in dict(g=[3, 7, 8, 9, 10, 11, 12], peer=2, offer=[4, 4, 4, 5, 4, 4, 4],
                     score=[10, 4, 8, 9, 6, 8, 7], q=[6, 10, 2, 6, 6, 6, 6],
                     role=[11, 11, 11, 11, 11, 10, 11], need=1, stock=[2]*6+[0],
                     rate=[5/6, 1, 1, 1, 2, 1, 1]).items():
        r[:, FIELDS.index(k)] = v
    hist = {k: np.ones(60) for k in ("days", "kinds", "breadth", "count", "paid",
                                      "retention", "past_time")}
    hist["kinds"][33] = 6
    idx, d, n = pairs(r, t, hist)
    assert n == 1 and idx.tolist() == [0]
    assert d["g"].tolist() == [[3, 10]]
    np.testing.assert_allclose(d["qty"], [[6., 2.5]])
    np.testing.assert_allclose(d["qty"]*d["rate"], 5.)


def test_expand_duplicate_keys_and_empty_matches():
    a, b = expand(np.array([2, 3, 2, 6]), np.array([3, 2, 4, 2]))
    assert a.tolist() == [0, 0, 1, 2, 2]
    assert b.tolist() == [1, 3, 0, 1, 3]


def test_gate_buffer_and_waste_threshold():
    result = available(np.array([4., 4., .8, 3.]), np.ones(4),
                       np.array([1., .8, .8, .8]), np.array([3., 3.01, 4., 10.]), np.full(4, 2.))
    np.testing.assert_allclose(result, [0., 0., 0., 3.-1/3], rtol=1e-6)
    np.testing.assert_allclose(waste(np.array([10., 11., 11.]), 5, np.array([2, 2, 6])), [0, .6, 0])


def test_later_receipts_cannot_fund_an_earlier_payment():
    t = np.zeros(3, dtype=TRADE)
    t["actor"], t["inventory"], t["y"], t["y_gross"] = 1, True, 2, 2.
    meta = np.zeros((3, 5))
    meta[:, 1], meta[:, 3] = [1., 5., 100.], 2.
    result = funded(t, meta, np.array([0, 0, 1]), np.full(3, 32), np.array([2., .9, 2.]))
    assert result.tolist() == [False, True, True]


def test_common_background_and_substitution_excludes_original_sellers():
    d = dict(key=np.array([[31, 32]]), chosen=np.array([[True, False]]),
             rate=np.full((1, 2), .2), pay_ask=np.ones((1, 2)),
             qty=np.array([[5., 5.]]), left=np.array([[5., 5.]]), cost=np.ones((1, 2)),
             offer=np.array([[6, 6]]), peer=np.array([[7, 8]]))
    rows = np.array([[1, 5, 3, 1, 10, 1, 1, 1, 6, 1, 1],
                     [1, 4, 3, 2, 10, 1, 1, 1, 1, 1, 1],
                     [1, 7, 3, 2, 20, .1, 1, 1, 1, 1, 1],
                     [1, 9, 6, 1, 20, .1, 1, 1, 6, 1, 1]], float)
    options(rows, d, "")
    np.testing.assert_allclose(d["gain"], .8*(5-1/3))
    np.testing.assert_allclose(d["strict"], d["gain"])
    p = purse(rows, d, d["left"])
    np.testing.assert_allclose(p["benefit"], d["gain"])
    other = np.array([[1, 9, 3, 5, 10, 1, 1, 1, 4, 1, 1]])
    options(np.vstack([rows, other]), d, "")
    assert not d["strict"].any()
    assert d["gain"].min() > 0
    rows[0, 8] = 16
    options(rows, d, "")
    assert d["gain"][0, 0] == 0


def test_reputation_coefficient_has_no_effect_on_reset():
    t = sensitivity(np.array([.3, .15]), np.array([[100., 90., .8]]*2), np.ones(2))
    assert t["stronger"][0] == .3
    assert t["strongest"][1] < t["stronger"][1] < .15 < t["no_signal"][1]
    assert t["neutral"][1] == pytest.approx(.15)


def test_forward_model_never_trains_on_later_payoffs():
    d = {k: np.array([[3., 2.], [1., 2.]]) for k in
         "rate pay_ask ask cover pressure multiple sales need production bid score days kinds "
         "breadth count paid retention past_time net1".split()}
    d.update(qty=np.ones((2, 2)), cycle=np.array([[414, 414], [415, 415]]),
             margin=np.ones((2, 2)), chosen=np.array([[True, False]]*2))
    before = dict(policies(d, d, "net1"))
    d["net1"][1, 0] = 900
    for name, result in policies(d, d, "net1"):
        np.testing.assert_array_equal(result, before[name])


@pytest.mark.parametrize("before", [False, True])
def test_quotes_leave_entire_state_unchanged(before):
    cfg = replace(research_config(2039), population=40, goods=6, acquaintances=5,
                  active_acquaintances=5, demand_candidates=6, supply_candidates=6)
    a, b = (SimulationEngine.create(config=cfg) for _ in range(2))
    b._inventory_choice_stride = 1
    b._quote_audit = True
    if before:
        b._quote_before = True
    observed = 0
    for _ in range(15):
        a.step()
        b.step()
        if not hasattr(b, "_quote_rows"):
            pytest.skip("Requires the isolated native quote audit")
        ref = dict(array_fields(a.state))
        for name, arr in array_fields(b.state):
            np.testing.assert_array_equal(arr, ref[name], err_msg=name)
        rows = b._quote_rows.reshape(-1, 11)
        observed += len(rows)
        assert len(b._quote_trades)//5 == len(b._inventory_trades)//9
        if before:
            np.testing.assert_array_equal(rows[:, 8], b._quote_opened.reshape(40, 6)[
                rows[:, 0].astype(int), rows[:, 3].astype(int)])
    assert observed
