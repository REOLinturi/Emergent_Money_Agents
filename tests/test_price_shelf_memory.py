from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.price_shelf_memory import (F, LAG, HORIZON, compare, contrasts, event_panel, forecast,
                                        fraction, refine, requirement, score_panels, shelves)


def test_same_cost_in_spite_of_an_excess_while_shortfall_counts_by_skill():
    inventory = np.array([[1., 20.],[0., 4.]])
    need = np.array([[2., 4.],[2., 4.]], F)
    speed = np.array([[1., 1.],[2., 100.]], F)
    assert requirement(speed,inventory,need,F(2.)).tolist()==[.5,.5]
    inventory[0,1] = 4.
    assert requirement(speed,inventory,need,F(2.)).tolist()==[.5,.5]
    inventory[1,0] = -1.e-10
    with pytest.raises(ValueError):
        requirement(speed,inventory,need,F(2.))


def test_own_turn_stock_includes_earlier_agent_but_not_own_or_later_trade():
    c = SimpleNamespace(small_needs_increase=1.05, lifestyle_promotion_threshold=1.05, cycle_time_budget=20)
    opening = dict(stock=np.full((3,2),1.), efficiency=np.ones((3,2), F))
    t = dict(actor=np.array([0,1,2]), peer=np.array([1,0,1]), x=np.array([0,1,1]), y=np.array([1,0,0]),
             x_gross=np.full(3,.5), y_net=np.full(3,.25), y_gross=np.full(3,.5), x_net=np.full(3,.25))
    base = np.full((3,2),4.,F)
    expected = opening["stock"].copy()
    expected[1] = [.5,1.25]
    level = np.ones(3,F)
    want = base+(level[:,None]*F(1.05)-F(1.))*base
    padded = want+(F(1.05)-F(1.))*base
    choices = dict(level=level, next_level=level*F(1.05),
                   expense=requirement(opening["efficiency"],expected,want,F(20)))
    previous = deque(maxlen=LAG)
    for i in range(LAG):
        current, earlier = shelves(c,opening,base,base,t,previous,choices)
        assert earlier is None
        np.testing.assert_array_equal(previous[-1],expected)
    earlier_shelf = previous[0].copy()
    # Double today's skill; the same coefficient applies to both shelf snapshots.
    opening["efficiency"] *= 2
    opening["stock"] += 1.
    choices["expense"] = requirement(opening["efficiency"],expected+1.,want,F(20))
    current, earlier = shelves(c,opening,base,base,t,previous,choices)
    np.testing.assert_array_equal(current,requirement(opening["efficiency"],expected+1.,padded,F(20)))
    np.testing.assert_array_equal(earlier,requirement(opening["efficiency"],earlier_shelf,padded,F(20)))
    np.testing.assert_allclose(current-earlier, -.05, atol=1e-6)


def fixture():
    x = np.full((51,3),2.,F)
    x[1:,:2]=2.1
    x[5:,0] = 2.2
    x[6:,0] = 2.4
    x[6:,1] = 2.0
    x[46:,1] = 2.1
    x[47:,2] = 2.1
    permitted = np.ones((50,3),bool)
    permitted[4,0] = False
    d = dict(level=x[:-1],next_level=x[1:],blocked=~permitted,step_50_margin_50=permitted)
    costs = [(np.array([.5,.2,1.]), None if i<LAG else np.array([.25,.25,1.])) for i in range(50)]
    y = x[1:].astype(float)
    y[8,0] = 2.25
    y[-1,1] = 1.35
    return d,costs,y,x[1:].copy().astype(float)


def test_first_promotion_selected_before_flags_and_last_four_days_excluded():
    data = fixture()
    panel = event_panel(*data)
    assert panel["person"].tolist()==[0,0,1]
    assert panel["day"].tolist()==[455,456,496]
    assert panel["first"].tolist()==[True,False,True]
    assert panel["lost"].tolist()==[False,True,True]
    assert panel["deep"].tolist()==[False,False,True]
    assert panel["missed"].all()
    assert panel["drain"].tolist()==[True,True,False]
    assert panel["blocked"].tolist()==[True,False,False]
    assert panel["cell"].tolist()==[7,7,6]
    data[2][8,0] = 1.3
    shock = event_panel(*data)
    assert shock["lost"].all()
    for col in ("day","person","first","work","cell","drain","blocked","time"):
        np.testing.assert_array_equal(shock[col],panel[col])


def test_incomplete_windows_and_unbalanced_state_rejected():
    d,costs,y,x = fixture()
    with pytest.raises(ValueError):
        event_panel(d,costs[1:],y,x)
    with pytest.raises(ValueError):
        event_panel(d,costs,y[:LAG+HORIZON],x[:LAG+HORIZON])
    costs[4]=(np.zeros(3),None)
    with pytest.raises(ValueError):
        event_panel(d,costs,y,x)


def test_only_overlapping_groups_identify_a_risk_difference():
    cell = np.repeat([0,1,2], [40,30,30])
    alert = np.r_[np.arange(40)<30,np.arange(30)<10,np.zeros(30,bool)]
    loss = np.r_[np.arange(40)<24,np.arange(30)>=10,np.zeros(30,bool)]
    r = contrasts(cell,alert,loss)
    assert (r["overlap"],r["pairs"],r["cells"]) == (70,20,2)
    assert r["gap"]==pytest.approx(-.1)
    assert r["risk_warned"]==.6 and r["risk_other"]==pytest.approx(1/3)
    assert r["risk_warned"] > r["risk_other"]
    assert contrasts(cell,alert,loss,11)["gap"] is None
    assert contrasts(cell,~alert&False,loss)["risk_warned"] is None
    assert fraction(0,0) is None


def test_forecast_uses_only_training_seed_and_falls_back_when_unseen():
    panel = event_panel(*fixture())
    other = {k:v.copy() for k,v in panel.items()}
    other["cell"]+=20
    outcome = "lost"
    pred = forecast(panel,other,outcome)
    for k in pred:
        np.testing.assert_allclose(pred[k],panel[outcome].mean())
    other["cell"]-=20
    old = forecast(panel,other,outcome)
    other[outcome] = ~other[outcome]
    for k,v in forecast(panel,other,outcome).items():
        np.testing.assert_array_equal(v,old[k])
    assert np.allclose(refine(np.array([1,1,2]),np.array([True,False,True]),np.array([1,2,3]),
                              np.array([0.,0.,.2])),[1/22,1/21,.2])
    sample = compare(panel,other,outcome)
    assert sample["changes"]["time_drain"]==sample["brier"]["time_drain"]-sample["brier"]["time"]
    assert score_panels({2129:panel,2131:other})["2129"]["first"]["lost"]["sample"]==2
    with pytest.raises(ValueError):
        score_panels({2129:panel})
