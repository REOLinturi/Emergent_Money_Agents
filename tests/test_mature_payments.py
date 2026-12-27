from dataclasses import replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields
from emergent_money.engine import SimulationEngine
from scripts.analyze_mature_payments import balance, outcomes, signals, new_outlet, new_route
from scripts.mature_capture import as_trades, TRADE, FIELDS
from scripts.mature_lots import assign
from scripts.payment_access import step
from scripts.run_inventory_pairs import research_config


def test_disjoint_slots_and_fractional_increments_above_six():
    t = np.zeros(9, dtype=TRADE)
    t["actor"], t["x"], t["x_net"] = 2, 4, 10.
    rows = np.zeros((9, len(FIELDS)))
    for k, v in dict(index=np.arange(9), stock=1, need=1, q=10, g=4, no_pay_q=[0, 10]+[3]*7).items():
        rows[:, FIELDS.index(k)] = v
    rows[0, FIELDS.index("stock")] = .9
    assigned, increments, depth = assign(rows, t)
    assert 0 not in assigned and 1 not in increments
    assert len(assigned) == 8 and len(increments) == 7
    assert set(assigned.values()).isdisjoint(h for h, _ in increments.values())
    assert all(delta == 7 for _, delta in increments.values())
    assert depth == 15


def test_history_credit_only_for_own_consumption():
    t = np.zeros(3, dtype=TRADE)
    t["actor"], t["peer"], t["x"], t["y"] = 2, 5, 6, 3
    t["inventory"] = [True, False, False]
    s = signals(t, np.array([True, False]))
    assert s["paid"][63] == 2 and s["binding"][63] == 1
    assert s["sold"][156] == 3 and s["paid"][156] == 0
    actors = np.array([2, 5, 2, 2])
    goods, peers = np.array([3, 6, 3, 3]), np.array([5, 2, 5, 7])
    np.testing.assert_array_equal(new_outlet(actors, goods, peers, s["receivers"]),
                                  [False, False, False, True])
    np.testing.assert_array_equal(new_route(actors, goods, peers, np.array([6, 3, 8, 6]), s["routes"]),
                                  [False, False, True, True])


def test_same_supplier_and_buyback_do_not_count_and_only_later_days_count(tmp_path):
    t = np.zeros(2, dtype=TRADE)
    t["actor"], t["peer"], t["x"], t["y"], t["x_net"] = 4, 7, 2, 5, 10.
    for day in range(380, 384):
        # Four later payments: same peer, buyback, binding whole lot, partial effect only.
        np.savez(tmp_path/f"uses_{day}.npz",
                 origins=np.array([[380, 0, 0, 10], [380, 0, 0, 10],
                                   [380, 1, 0, 10], [380, 1, 1, 3]]),
                 ids=np.arange(4), actor=[4]*4, peer=[7, 8, 8, 8], x=[9, 5, 9, 9], y=[2]*4,
                 removed=[10, 10, 10, 3], retained=[0, 0, 0, 4], lot_best=[0, 0, 0, 6],
                 lot_sum=[0, 0, 0, 6], lot_cost=[0, 0, 0, 2], cost=[1]*4, q=[6]*4,
                 spare=[0]*4, time=[10]*4)
    examples = {}
    out = outcomes(tmp_path, 380, t, np.arange(2), np.array([10, 3]), examples)
    np.testing.assert_array_equal(out["none"], [False, True])
    np.testing.assert_array_equal(out["inc_none"], [False, False])
    np.testing.assert_array_equal(out["inc_dearer"], [False, True])
    assert examples["rare_price"]["end"] == 381


def test_balance_uses_only_common_support():
    mask = np.ones(5, bool)
    d = dict(hit=np.array([1, 1, 0, 1, 1]))
    report = balance(d, mask, [np.array([0, 0, 0, 0, 1])], np.array([0, 0, 0, 1, 1], bool), ["hit"])
    assert report["weight"] == 1 and report["with"]["n"] == 1
    assert report["without"]["hit"] == pytest.approx(2/3)


def test_lot_and_smaller_increment_have_no_effect_on_live_ledger():
    cfg = replace(research_config(2039), population=40, goods=6, acquaintances=5,
                  active_acquaintances=5, demand_candidates=6, supply_candidates=6)
    ref = SimulationEngine.create(config=cfg)
    sim = SimulationEngine.create(config=cfg)
    ref._inventory_choice_stride = sim._inventory_choice_stride = 1
    seen = False
    for age in range(14):
        ref.step()
        if not hasattr(ref, "_inventory_trades"):
            pytest.skip("Needs the instrumented build")
        t = as_trades(ref)
        select = np.flatnonzero(t["inventory"])
        _, j = np.unique(t["actor"][select]*6+t["x"][select], return_index=True)
        select = select[j]
        sim._payment_picks = {int(i): 6 for i in select}
        sim._payment_increments = {int(i): (7, float(t["x_net"][i]/3)) for i in select}
        if age == 0:
            sim._payment_access = np.zeros((8, 40, 6))
        try:
            step(sim, age+6)
        except (ValueError, RuntimeError) as err:
            if "Invalid payment window" in str(err) or "isolated payment access" in str(err):
                pytest.skip("Needs the mature-lot build")
            raise
        for k, v in array_fields(ref.state):
            np.testing.assert_array_equal(dict(array_fields(sim.state))[k], v)
        np.testing.assert_array_equal(ref._inventory_trades, sim._inventory_trades)
        assert np.all(sim._payment_access[7] <= sim._payment_access[6])
        seen |= bool(np.any((sim._payment_access[7] > 0) &
                            (sim._payment_access[7] < sim._payment_access[6])))
    assert seen
