from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.price_capacity import capacity, scenario
from scripts.run_price_trials import configuration
from scripts.continue_price_network import schedule, preserve, product_observations
from scripts.trace_inventory_circulation import TRADE


def test_peak_is_a_fixed_point_not_a_delivery_forecast():
    c = configuration(2129,"buffer-hold")
    q = capacity(c)
    b = c.base_need_vector().astype(float)
    steady = np.sqrt((1.+q/(1.-c.activity_discount))/(c.history*b))
    np.testing.assert_allclose(q/c.cycle_time_budget,steady,rtol=1.e-12)
    no = scenario(c,b*20,10_000,0,1.)
    more = scenario(c,b*20,10_000,4,.9)
    assert c.cycle_time_budget==9455 and no["minimum"][:5]==[1,1,1,1,2]
    assert no["minimum"][-1]==1450 and more["minimum"][-1]==2210
    assert no["sum_minima"]==9457 and more["sum_minima"]==14402
    assert more["share_time"][0] < .1
    assert no["steady_speed"][0] < steady[0]
    with pytest.raises(ValueError):
        scenario(c,b,10_000,-1,.9)
    with pytest.raises(ValueError):
        capacity(replace(c,activity_discount=1.))


def test_long_schedule_is_additive():
    early, late = schedule(0,500),schedule(500,3000)
    assert early+late==schedule(0,3000)
    assert all(preserve(x) for x in (40,450,500,950,2950,3000))
    with pytest.raises(ValueError):
        schedule(400,500)
    with pytest.raises(ValueError):
        schedule(500,500)


def test_goods_accounts_separate_inventory_barter():
    c = SimpleNamespace(goods=2,cycle_time_budget=20.,small_needs_increase=1.05)
    base = np.array([[1.,4.],[1.,4.]],np.float32)
    s = SimpleNamespace(base_need=base,market=SimpleNamespace(previous_elastic_need=base[0]),
                        needs_level=np.array([1.,2.],np.float32),need=base*0.,
                        stock=base*5.,produced_this_period=base.copy(),role=base*11,spoilage=base*.01)
    t = np.zeros(2,dtype=TRADE)
    t["actor"],t["peer"],t["x"],t["y"] = 0,1,0,1
    t["inventory"] = [True,False]
    t["x_gross"],t["x_net"],t["y_gross"],t["y_net"] = 3.,2.,6.,4.
    data = product_observations(c,s,base,t)
    assert data["pay"]==[0,1] and data["direct"]==[2,0]
    assert data["effective"]==[2.,2.] and data["focus"]==[.05,.05]
    assert data["gross"]==[6,12] and data["losses"]==[2,4]
    assert data["consumption"]==[3.,12.]
