from types import SimpleNamespace
import numpy as np
import pytest

from scripts.price_target_material import consumption, reconstruct, outcomes


def amounts():
    baseline = np.array([[1.,10.],[1.,10.]],np.float32)
    target = np.array([[1.,17.],[1.,10.]],np.float32)
    delivered = np.array([[.80,17.],[1.,10.]])
    return baseline,target,delivered


def test_a_large_total_does_not_make_a_complete_basket():
    baseline,target,delivered = amounts()
    x = outcomes(delivered,baseline,target)
    assert x["missing"]==x["target"]==x["hidden_by_volume"]==x["both"]==1
    assert x["fixed"]==.9 and x["median"]>1.
    delivered[0,0]=.97
    x = outcomes(delivered,baseline,target)
    assert x["missing"]==1 and x["target"]==0


def test_consumption_counts_spoilage_and_friction_once():
    supply = np.array([[8.,0.],[0.,7.]])
    old = np.zeros_like(supply)
    exchanged = np.array([[-5.,2.],[4.5,-3.]])
    expired = np.array([[1.,0.],[0.,1.]])
    closing = np.array([[0.,2.],[3.,2.]])
    result = consumption(old,closing,supply,expired,exchanged)
    np.testing.assert_array_equal(result,[[2.,0.],[1.5,1.]])
    assert result.sum()==supply.sum()-closing.sum()-expired.sum()-1.5


def test_reconstruct_sub_lot_only_for_touched_item_and_earlier_trades():
    baseline,_,_ = amounts()
    prior = np.array([[0.,11.],[3.,9.]])
    t = dict(actor=np.array([0]),peer=np.array([1]),x=np.array([0]),y=np.array([1]),
             x_net=np.array([.8]),x_gross=np.array([1.]),y_net=np.array([.8]),
             y_gross=np.array([1.]),inventory=np.array([False]))
    cfg = SimpleNamespace(cycle_time_budget=11.,min_trade_quantity=.5)
    physical, delta = reconstruct(cfg,prior,np.ones_like(baseline),baseline,baseline,t)
    np.testing.assert_allclose(physical,[[.8,10.],[1.,10.]])
    np.testing.assert_allclose(delta,[[.8,-1.],[-1.,.8]])
    assert outcomes(physical,baseline,baseline)["missing"]==1


@pytest.mark.parametrize("value", [np.inf,np.nan,-1])
def test_bad_delivery_is_not_a_valid_household(value):
    baseline, target, delivered = amounts()
    delivered[1,0] = value
    with pytest.raises(ValueError):
        outcomes(delivered,baseline,target)
