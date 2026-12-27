from dataclasses import replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields
from emergent_money.engine import SimulationEngine
from scripts.payment_access import FIELDS, SCENARIOS, stats, step, validate
from scripts.payment_lots import FIELDS as CHOICE_FIELDS, picks
from scripts.trace_inventory_circulation import TRADE
from scripts.run_inventory_pairs import research_config


def test_separate_good_from_lot_partial_and_binding_time():
    r = {k: np.zeros(5) for k in FIELDS}
    for k in ("matched", "cost", "q", "held", "removed", "time"):
        r[k] = np.ones(5)
    r["spare"] = np.array([0., -2., 1., 0., 0.])
    r["retained"][2] = 1.
    r["actor"] = np.arange(5)
    for s in SCENARIOS:
        r[s+"_best"][:] = [0, 0, 0, .6, 1.]
        r[s+"_sum"][:] = [0, 0, 0, 1.2, 1.]
        r[s+"_disjoint"][:] = [0, 0, 0, 1., 1.]
        r[s+"_cost"][4] = 1.5
    for s in ("lot", "all"):
        for k in ("best", "sum", "disjoint", "cost"):
            r[s+"_"+k][2] = 1.
    validate(r)
    result = stats(r, np.ones(5, bool), [4., 3., 12.])
    assert result["lot_none"] == 2 and result["good_none"] == 3
    assert result["lot_short"] == 2 and result["lot_new_short"] == 1
    assert result["lot_incomplete"] == 3 and result["lot_mixed"] == 1
    assert result["lot_dearer"] == 1 and result["lot_saved"] == .5
    r["matched"][2] = 0
    with pytest.raises(AssertionError, match="Missing actual"):
        validate(r)


def test_same_trades_and_state_with_rolling_windows():
    cfg = replace(research_config(2039), population=40, goods=6, acquaintances=5,
                  active_acquaintances=5, demand_candidates=6, supply_candidates=6)
    a = SimulationEngine.create(config=cfg)
    b = SimulationEngine.create(config=cfg)
    a._inventory_choice_stride = 1
    seen = 0
    for age in range(18):
        a.step()
        try:
            _, r = step(b, age)
        except RuntimeError as err:
            if "isolated payment access" in str(err):
                pytest.skip(str(err))
            raise
        for key, x in array_fields(a.state):
            np.testing.assert_array_equal(dict(array_fields(b.state))[key], x, err_msg=key)
        if age < 5:
            assert r is None
            continue
        trades = a._inventory_trades.reshape(-1, 9)
        actual = trades[trades[:, 2] == 0]
        np.testing.assert_array_equal(actual[:, [0, 1, 3, 4, 5, 8]],
                                      np.column_stack([r[k] for k in FIELDS[:6]]))
        seen += len(actual)
    assert seen > 0


def test_picks_require_feasible_rival_and_no_same_day_payment():
    trades = np.zeros(3, dtype=TRADE)
    trades["actor"] = 4
    trades["x"] = [5, 1, 2]
    trades["y"] = [2, 4, 4]
    trades["inventory"] = [False, True, True]
    rows = np.zeros((4, len(CHOICE_FIELDS)))
    for field, values in dict(index=[1, 1, 2, 2], g=[1, 3, 2, 3], stock=1, need=1, q=1,
                              no_pay_q=[0, 1, 0, 1]).items():
        rows[:, CHOICE_FIELDS.index(field)] = values
    np.testing.assert_array_equal(picks(rows, trades), [1])
    rows[1, CHOICE_FIELDS.index("q")] = 0
    assert not len(picks(rows, trades))


def test_single_lot_tags_do_not_pool_repeated_purchases():
    cfg = replace(research_config(2039), population=40, goods=6, acquaintances=5,
                  active_acquaintances=5, demand_candidates=6, supply_candidates=6)
    reference = SimulationEngine.create(config=cfg)
    probe = SimulationEngine.create(config=cfg)
    reference._inventory_choice_stride = 1
    seen = False
    for age in range(12):
        reference.step()
        if not hasattr(reference, "_inventory_trades"):
            pytest.skip("Requires the isolated choice audit build")
        trades = reference._inventory_trades.reshape(-1, 9)
        tags = {}
        if age >= 4:
            for i in np.flatnonzero(trades[:, 2] == 1):
                a, g = trades[i, [0, 3]].astype(int)
                key = (a, g)
                tags.setdefault(key, []).append(int(i))
        probe._payment_picks = {i: j for ids in tags.values() for j, i in enumerate(ids[:6])}
        if age >= 5:
            probe._payment_access = previous
        try:
            _, r = step(probe, age)
        except RuntimeError as err:
            if "isolated payment access" in str(err):
                pytest.skip(str(err))
            raise
        if age >= 5:
            actual = np.asarray(probe._payment_tags, dtype=int).reshape(-1, 2)
            for i, (index, h) in enumerate(actual):
                a, g = int(r["actor"][i]), int(r["y"][i])
                assert trades[index, 2] == 0 and trades[index, 5] == r["q"][i]
                assert 0 < r["removed"][i] <= previous[h, a, g]
                seen |= h > 0
        previous = np.zeros_like(probe._payment_access)
        for i, h in probe._payment_picks.items():
            a, g = trades[i, [0, 3]].astype(int)
            assert probe._payment_access[h, a, g] <= trades[i, 5]
            previous[h, a, g] = probe._payment_access[h, a, g]
        np.testing.assert_array_equal(reference.state.stock, probe.state.stock)
    assert seen
