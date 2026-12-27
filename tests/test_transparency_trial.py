from collections import deque
from dataclasses import replace

import numpy as np
import pytest

from emergent_money.agent_wave_probe import array_fields
from emergent_money.engine import SimulationEngine
from scripts.mature_capture import as_trades, research_config
from scripts.trace_inventory_circulation import TRADE
from scripts.transparency_trial import WINDOW, history, measure, observe, terms
from scripts.transparency_results import summarize
from emergent_money.legacy_cycle_native import _load_native_search_module


def trades(rows):
    t = np.zeros(len(rows), dtype=TRADE)
    for k, v in zip(("actor", "peer", "x", "y"), zip(*rows)):
        t[k] = v
    return t


def test_repeated_trades_do_not_give_breadth_or_reward_only_incoming():
    t = trades([(0, 1, 0, 1), (0, 1, 1, 0)]*50+[(0, 2, 0, 1)])
    known, credit, _ = history([observe(t, 6, 3)], 6, 3)
    assert known[0, 1] and known[1, 0] and not known[0, 4]
    assert not credit.any()


def test_own_experience_is_symmetric_quantity_independent_and_expires():
    t = trades([(0, 1, 1, 0), (0, 2, 1, 0), (3, 0, 1, 0), (4, 0, 1, 0)])
    t["x_net"] = 1.e6
    days = deque([observe(t, 6, 3)], maxlen=WINDOW)
    new = observe(trades([(3, 5, 1, 0)]), 6, 3)
    days.extend([new]*(WINDOW-1))
    known, relief, _ = history(days, 6, 3)
    np.testing.assert_allclose(relief[0], [1/6, 1/6, 0.])
    assert not relief[1:].any()
    assert known[0, 4] and not known[0, 5]
    days.append(new)
    known, relief, _ = history(days, 6, 3)
    assert not known[0, 4] and not relief.any()


def test_persistent_diverse_is_only_an_observer_label():
    t = trades([(0, 1+i%2, i+1, 0) for i in range(6)])
    _, relief, media = history([observe(t, 4, 7)]*5, 4, 7)
    assert media[0, 0] and not relief[0, 0]


def test_two_legs_use_different_receivers_and_only_first_counts_as_new():
    t = trades([(0, 1, 0, 1), (1, 0, 1, 0), (0, 2, 0, 1)])
    raw = np.full((3, 3), .7, np.float32)
    raw[:2, 2] = -1
    relief = np.array([[.25, 0], [0, .125], [0, .25]], np.float32)
    known = np.zeros((3, 3), bool)
    known[0, 2] = known[2, 0] = True
    t["x_net"] = t["y_net"] = 1
    t["x_gross"] = 1./terms(raw[:, 0], np.array([.25, .125, 0], np.float32)).astype(float)
    t["y_gross"] = 1./terms(raw[:, 1], np.array([.125, .25, 0], np.float32)).astype(float)
    result = measure(t, raw, known, relief, relief > 0, True, np.ones_like(relief))
    assert result["new_dyads"] == 1
    assert result["groups"]["new"][0] == 1
    assert result["groups"]["old"][0] == 1
    assert result["groups"]["missing_familiar"][1] == pytest.approx(.2625)


def test_summary_weights_trades_not_days_and_handles_empty_rare_group():
    def row(n, pct):
        return dict(metrics=dict(cycle=n, proposed_trade_count=n, accepted_trade_count=n,
                                 living_standard_mean=1),
                    groups={k: [n, n*pct, 0., 0.] if k == "pay" else [0]*4
                            for k in ("pay", "broad", "other", "rare", "rare_broad",
                                      "new", "new_broad", "new_other", "new_rare")},
                    initiated=1, rare_work=0, consumption_work=1, sales_price_max=1,
                    purchase_price_max=1, stock_max=1)
    stats = summarize([row(1, .2), row(3, .1)])
    assert stats["by_trade"]["pay"]["loss"] == pytest.approx(.125)
    assert stats["by_trade"]["rare"]["loss"] is None
    assert stats["rare_within_broad"] is None
    assert stats["friction_benchmark"]["new_payments"]["two_transfers"] is None
    r = row(10, .1)
    r["groups"]["broad"] = [5, .5, 0., 0.]
    r["groups"]["other"] = [5, .95, 0., 0.]
    r["groups"]["new"] = [3, .45, .2, .60]
    r["groups"]["new_rare"] = [1, .15, .1, .18]
    results = summarize([r])
    assert results["new_payments_by_rarity"]["g8_g29"]["relief_on_observed_payments"] == pytest.approx(.06)
    bench = results["friction_benchmark"]["payments"]
    assert bench["two_transfers"] == pytest.approx(.19)
    assert bench["max_loss_per_transfer"] == pytest.approx(.1)


@pytest.mark.parametrize("strength", [0., .3])
def test_native_ledger_no_effect_on_known_and_actual_losses_match(monkeypatch, strength):
    if not getattr(_load_native_search_module(), "RECEIVER_STUDY_ABI", 0):
        pytest.skip("Requires isolated receiver study build")
    monkeypatch.setenv("EM_NATIVE_BASKET_SEARCH", "optimized")
    n, g = 50, 8
    cfg = replace(research_config(2039), population=n, goods=g, demand_candidates=g,
                  supply_candidates=g, acquaintances=8, active_acquaintances=8)
    base, trial = (SimulationEngine.create(config=cfg) for _ in range(2))
    trial._inventory_choice_stride = 1_000_000
    trial._transparency_log = True
    relief = np.full((n, g), strength, np.float32)
    touched = False
    for i in range(16):
        known = np.full((n, n), i < 7, bool)
        trial._receiver_relief, trial._receiver_known = relief, known
        base.step()
        trial.step()
        t = as_trades(trial)
        log = trial._transparency_log.reshape(len(t), 3)
        measure(t, log, known, relief, relief > 0, True, trial.state.efficiency)
        if i < 7 or not strength:
            ref = dict(array_fields(base.state))
            for k, v in array_fields(trial.state):
                np.testing.assert_array_equal(v, ref[k], err_msg=k)
        elif (log[:, 2] < 0).any():
            touched = True
    assert touched or not strength
    trial._receiver_relief[0, 0] = .6
    with pytest.raises(ValueError, match="Invalid receiver"):
        trial.step()
