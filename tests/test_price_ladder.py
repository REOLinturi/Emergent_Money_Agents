from types import SimpleNamespace

import numpy as np
import pytest

from scripts.price_ladder import alternatives, analyze, evaluate, funded, rungs
from scripts.measure_price_cycles import scaled_config


def test_exact_ladder_is_not_the_same_as_a_rounded_power():
    a = rungs()[64]
    assert a == np.float32(22.704603)
    assert a != np.float32(1.05**64)


def test_smaller_steps_do_not_break_replacement_ceiling():
    cost = np.array([20., 25., 19., 1.], dtype=np.float32)
    spare = {k:np.ones_like(cost) for k in (1., 2.5, 5.)}
    votes = alternatives(cost, spare, np.array([True, True, True, False]))
    assert votes["step_50_margin_50"].tolist() == [False, False, True, False]
    assert votes["step_10_margin_50"].tolist() == [False, False, True, False]
    assert votes["step_50_margin_25"].tolist() == [True, True, True, False]


def test_shorter_step_can_help_when_gap_and_not_cost_binds():
    cost = np.ones(3, dtype=np.float32)
    left = {k:np.array(v, dtype=np.float32) for k, v in
            [(5., [-.1, 0., .02]), (2.5, [-.1, .06, .02]), (1., [.01, .1, .02])]}
    votes = alternatives(cost, left, np.ones(3, bool))
    assert not votes["step_50_margin_50"].any()
    assert votes["step_25_margin_50"].tolist() == [False, True, False]
    assert votes["step_50_margin_10"].tolist() == [False, False, True]
    left[1.][1] = -1.
    with pytest.raises(ValueError):
        alternatives(cost, left, np.ones(3, bool))


def test_feasible_at_cost_ceiling_with_inventory_on_hand():
    stock = np.array([[8., 7.], [1., 2.]])
    target = np.array([[8., 6.], [2., 4.]], dtype=np.float32)
    budget = funded(np.array([[2., 4.], [2., 4.]], dtype=np.float32), stock, target, 1.)
    assert budget.tolist() == [1., 0.]


def test_constant_fraction_does_not_imply_same_people():
    g = rungs()
    x = g[[64, 64, 63, 1]]
    y = g[[64, 65, 64, 1]]
    q = np.ones(4, bool)
    def frame(old, new):
        return dict(level=old, next_level=new, ceiling=q, stocked=q, covered=q,
                    replacement=q.astype(float), expense=q.astype(float))
    data = analyze([frame(x, y), frame(y, y)])
    assert data["counts"] == dict(ever_focal=3, start=2, end=2, left=1, arrived=1)
    assert data["samples"]["grid"]["all"] == 4
    assert data["samples"]["stayed_focal"]["people"] == 1
    assert data["samples"]["focal"]["turns"] == 4
    with pytest.raises(ValueError):
        analyze([frame(x, y), frame(x, y)])


@pytest.mark.parametrize("arm", ["buffer-hold", "stocked-hold", "pause-hold"])
def test_same_choices_as_chronological_check_when_all_goods_stocked(arm):
    c = scaled_config(2129, arm, 4, 2, 2)
    s = SimpleNamespace(base_need=np.tile(np.array([1.,4.], dtype=np.float32),(4,1)),
                        needs_level=np.full(4, 1.05, dtype=np.float32))
    pre = dict(needs_level=np.ones(4,np.float32), period_failure=np.zeros(4,bool),
               period_time_debt=np.zeros(4), stock=np.full((4,2), 100.),
               recent_purchases=np.zeros((4,2),np.float32), purchase_price=np.ones((4,2),np.float32),
               efficiency=np.ones((4,2),np.float32))
    trades = np.empty(0, dtype=[(k, 'i4' if k in ('actor','peer','x','y') else 'f4')
                           for k in ('actor','peer','x','y','x_net','x_gross','y_net','y_gross','inventory')])
    solution = evaluate(c, pre, s, trades, s.base_need)
    assert solution["stocked"].all() and solution["step_50_margin_50"].all()
    s.needs_level[0] = 1.
    with pytest.raises(AssertionError):
        evaluate(c, pre, s, trades, s.base_need)
