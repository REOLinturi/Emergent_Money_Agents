from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields
from emergent_money.engine import SimulationEngine
from scripts.analyze_inventory_choices import compare_pairs, exact_later, history, spends_later, within_turn, GOODS
from scripts.run_inventory_pairs import research_config
from scripts.trace_inventory_circulation import TRADE
from scripts.trace_inventory_choices import FIELDS, audit


def test_history_uses_own_spending_for_needs_but_both_directions_for_friction():
    t = np.array([(1, 2, 0, False, 3, 4, 10, 11, 6., 4., 7., 5.),
                  (1, 2, 0, False, 3, 4, 10, 11, 6., 4., 7., 5.),
                  (1, 3, 1, False, 3, 4, 10, 11, 3., 1., 4., 2.)], dtype=TRADE)
    r = history(t)
    me, peer = GOODS+4, 2*GOODS+3
    assert r["outlets"][me] == 1
    assert r["payments"][me] == 2 and r["payments"][peer] == 0
    assert r["transfers"][me] == 3
    assert r["retention"][me] == pytest.approx(9/12)
    assert r["back_rate"][me*GOODS+3] == pytest.approx(15/12)
    assert r["back_rate"][peer*GOODS+4] == pytest.approx(8/14)


def test_later_is_same_actor_same_product_strictly_later():
    result = within_turn(np.array([1, 1, 1, 1, 2]), np.array([3, 4, 4, 5, 5]),
                         np.array([0, 0, 1, 1, 2]), np.array([True, False, True, False, True]))
    np.testing.assert_array_equal(result, [False, True, False, False, False])


def test_exact_later_requires_same_payment_and_same_partner():
    actual = exact_later(np.ones(4, int), np.ones(4, int), np.array([4, 5, 5, 5]),
                         np.array([8, 7, 8, 8]), np.arange(4), np.array([False, False, False, True]))
    np.testing.assert_array_equal(actual, [False, False, True, False])


def test_spending_requires_another_supplier_and_another_good_for_own_use():
    winner = np.array([(1, 2, 1, False, 3, 4, 10, 11, 6., 4., 7., 5.)], dtype=TRADE)
    t = np.repeat(winner, 5)
    t["inventory"] = [0, 0, 0, 1, 0]
    t["peer"] = [2, 2, 5, 5, 5]
    t["x"] = [4, 6, 4, 6, 6]
    t["y"] = 3
    assert not spends_later(winner, t[:0])[0]
    assert not spends_later(winner, t[:4])[0]
    assert spends_later(winner, t)[0]


def test_pair_comparison_weights_decisions_not_rivals():
    out = Counter()
    compare_pairs(out, "x", np.array([False, True, True, False, True]),
                  np.array([1, 2, 0, 0, 3]), np.array([0, 0, 0, 3, 3]))
    assert out == {"x_sets": 2, "x_higher": .5, "x_lower": 1.5}


def test_infeasible_runner_up_does_not_count_and_wrong_winner_fails():
    t = np.array([(1, 2, 1, False, 3, 4, 10, 11, 6., 4., 7., 5.)], dtype=TRADE)
    rows = np.zeros((2, len(FIELDS)))
    for k, v in dict(g=[3, 7], peer=2, offer=4, score=[10, 5], q=[6, 0], rate=5/6).items():
        rows[:, FIELDS.index(k)] = v
    assert audit(rows, t, 2, 10) == dict(decisions=1, finalists=2, feasible=1)
    rows[0, FIELDS.index("score")] = 2.
    with pytest.raises(AssertionError):
        audit(rows, t, 2, 10)


def test_observation_leaves_all_state_unchanged_including_friend_replacement():
    cfg = replace(research_config(2039), population=40, goods=6, acquaintances=5,
                  active_acquaintances=5, demand_candidates=6, supply_candidates=6)
    a = SimulationEngine.create(config=cfg)
    b = SimulationEngine.create(config=cfg)
    b._inventory_choice_stride = 1
    changed = False
    excluded = False
    for _ in range(18):
        before = b.state.friend_id.copy()
        a.step()
        b.step()
        if not hasattr(b, "_inventory_choices"):
            pytest.skip("Requires the isolated choice audit build")
        observed = dict(array_fields(b.state))
        for key, x in array_fields(a.state):
            np.testing.assert_array_equal(observed[key], x, err_msg=key)
        changed |= bool(((before >= 0) & (before != b.state.friend_id)).any())
        assert np.all(b._inventory_no_pay <= b.state.friend_sold)
        excluded |= bool((b._inventory_no_pay < b.state.friend_sold).any())
    assert changed and excluded
