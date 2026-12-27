from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields
from emergent_money.engine import SimulationEngine
from scripts.analyze_positions import flags, history, ledger, matched, GOODS, SIZE
from scripts.mature_capture import as_trades, TRADE
from scripts.payment_access import step
from scripts.position_capture import FIRST, HORIZON, opening, unpack
from scripts.position_forecast import FIT, TEST, sample, fit, predict, TARGETS
from scripts.run_inventory_pairs import research_config


def test_opening_keeps_own_reserve_and_does_not_alias_stock():
    state = SimpleNamespace(base_need=np.array([[5, 5, 5]], np.float32),
                            market=SimpleNamespace(elastic_need=np.array([2, 2, 2], np.float32)),
                            needs_level=np.array([2], np.float32), stock=np.array([[3., 8., 10.]]),
                            sales_price=np.ones((1, 3)), purchase_price=np.ones((1, 3)),
                            role=np.ones((1, 3)))
    p = opening(state)
    state.stock.fill(0)
    np.testing.assert_array_equal(p["free"], [[0., 0., 3.]])


def test_dyads_both_ways_repeated_acceptors_and_same_day_order(tmp_path):
    t = np.zeros(5, dtype=TRADE)
    t["actor"], t["peer"] = [2, 1, 1, 1, 1], [1, 2, 2, 3, 3]
    t["inventory"] = [1, 0, 0, 1, 0]
    t["x"], t["y"] = [3, 8, 8, 5, 7], [5, 3, 3, 4, 3]
    t["x_net"], t["y_net"], t["x_gross"], t["y_gross"] = 9, 8, 10, 10
    dates = dict(pairs=np.zeros(10000), goods=np.zeros(400000))
    for day in (377, 380):
        np.savez(tmp_path/f"trade_{day}.npz", trades=t, good_none=np.zeros(3, bool))
        d = ledger(tmp_path, dates, day)
        np.testing.assert_array_equal(d["last_pair"], [day]*3)
        np.testing.assert_array_equal(d["last_product"], [day, day, 0 if day == 377 else 377])
    h = history([d], {"ask": np.ones(SIZE)})
    k = GOODS+3
    assert h["count"][k] == 4 and h["breadth"][k] == 2
    assert h["paid"][k] == 3 and h["pay_peers"][k] == 2
    assert h["contacts"][k] == 2
    assert h["paid"][2*GOODS+5] == 0


def test_no_missing_alternatives_without_opening_stock_and_no_lookahead():
    d = dict(pay=np.array([1, 3002, 6003]), last_pair=np.array([375, 370, 0]),
             last_product=np.array([370, 370, 0]), none=np.ones(3, bool))
    for k in ("short", "partial", "upper_short", "cut", "dearer", "blocked"):
        d[k] = np.tile([True, True, False], (7, 1))
    mark = flags([d]*7, 380)
    assert mark["product"][:3].all() and not mark["none"][2]
    assert mark["fresh_none"][0] and not mark["stranger_none"][0]
    assert mark["stranger_none"][1] and not mark["distant"][1]
    d["blocked"][:3] = False
    mark = flags([d]*7, 380)
    assert not mark["none"].any() and mark["week"][1]


def test_common_support_and_empty_overlap():
    d = dict(key=np.arange(5)*GOODS, hit=np.array([True, True, False, True, True]))
    groups = [np.array([10, 10, 10, 10, 20])]
    wide = np.array([False, False, False, True, True])
    r = matched(d, np.arange(5), groups, wide, ["hit"])
    assert r["weight"] == 1 and r["wide"]["n"] == 1
    assert r["narrow"]["hit"] == pytest.approx(2/3)
    assert matched(d, np.arange(3), groups, wide, ["hit"])["weight"] == 0
    assert matched(d, np.arange(0), groups, wide, ["hit"])["weight"] == 0


def test_training_labels_finish_before_test_and_history_does_not_peek():
    day = np.arange(FIRST, FIRST+71)
    d = dict(key=np.ones(len(day), int), cycle=day, use=day >= FIT, fresh=day >= FIT)
    d.update({k: day >= TEST for k in TARGETS})
    idx, hist, y = sample(d, True)
    assert day[idx[0]] == FIT and day[idx[-1]] == 449
    assert day[idx[day[idx] < TEST][-1]] + 2 < TEST
    assert np.all(np.diff(day[idx]) == 3)
    assert (hist[0] == 5).all() and not np.any(hist[1:])
    assert not y[day[idx] < TEST].any()


def test_forecast_damped_fit_with_sparse_outcomes():
    x = np.column_stack([np.ones(1000), np.arange(1000) > 989, np.ones(1000)])
    y = (np.arange(1000) > 994)[:, None].astype(float)
    p = predict(x, fit(x, y))
    assert np.isfinite(p).all() and p[-1] > p[0]
    assert p.sum() == pytest.approx(5., abs=1e-4)


def test_rolling_positions_never_refill_or_change_the_economy():
    cfg = replace(research_config(2039), population=40, goods=6, acquaintances=5,
                  active_acquaintances=5, demand_candidates=6, supply_candidates=6)
    ref = SimulationEngine.create(config=cfg)
    sim = SimulationEngine.create(config=cfg)
    sim._inventory_choice_stride = ref._inventory_choice_stride = 1
    sim._payment_picks = {}
    starts = np.zeros((HORIZON, 40, 6))
    ref._payment_access = np.zeros((6, 40, 6))
    sim._payment_access = starts.copy()
    seen = False
    for n in range(FIRST, FIRST+17):
        try:
            _, good = step(ref, n-FIRST+6)
        except RuntimeError as exc:
            if "isolated payment access" in str(exc):
                pytest.skip(str(exc))
            raise
        starts[n % HORIZON] = opening(sim.state)["free"]
        sim._payment_access[n % HORIZON] = starts[n % HORIZON]
        before = sim._payment_access.copy()
        try:
            _, r = step(sim, n-FIRST+6)
        except ValueError as exc:
            if "Invalid payment window" in str(exc):
                pytest.skip("Needs the extended observation build")
            raise
        assert np.all(sim._payment_access <= before)
        t = as_trades(ref)
        np.testing.assert_array_equal(sim._inventory_trades, ref._inventory_trades)
        for k, v in array_fields(ref.state):
            np.testing.assert_array_equal(dict(array_fields(sim.state))[k], v)
        obs = unpack(n, sim, r, t, good["good_best"] == 0, starts)
        assert not obs["none"][:, good["good_best"] > 0].any()
        seen |= bool(obs["removed"][1:].any())
    assert seen
