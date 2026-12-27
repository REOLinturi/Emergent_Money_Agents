import numpy as np
import pytest

from scripts.price_drawdown import balance, reasons, receipt_profile, transfers
from scripts.price_relationships import pack


def example():
    return dict(actor=np.array([0,2]), peer=np.array([1,0]), x=np.array([1,0]), y=np.array([0,1]),
                x_net=np.array([3.,2.]),x_gross=np.array([4.,3.]),
                y_net=np.array([5.,6.]),y_gross=np.array([6.,8.]))


def test_barter_legs_and_stock_account_only_charge_cost_once():
    f,k = transfers(example(),3,2)
    assert set(k)=={pack(0,0,1,3),pack(0,0,2,3),pack(1,1,0,3),pack(1,2,0,3)}
    assert f["incoming"][0,1]==9 and f["outgoing"][0,0]==9
    for g in (0,1):
        assert f["outgoing"][:,g].sum()-f["incoming"][:,g].sum()==f["friction"][:,g].sum()
    prior = np.array([[10.,0.],[0.,5.],[0.,10.]])
    f.update(consumption=np.ones_like(prior),production=prior*.5,spoilage=prior*.1)
    final = prior*1.4+f["incoming"]-f["outgoing"]-1
    assert balance(prior,final,f)<1.e-7
    with pytest.raises(ValueError):
        balance(prior,final-f["friction"],f)


@pytest.mark.parametrize("value", [-1.,0.,4.5,np.nan])
def test_bad_delivery_rejected(value):
    t = example()
    t["x_net"][0] = value
    with pytest.raises(ValueError):
        transfers(t,3,2)


def test_same_flow_defeats_other_categories_and_two_simultaneous_pauses_count_once():
    t = example()
    f,k = transfers(t,4,2)
    h = np.array(sorted([pack(0,0,1,4),pack(0,0,2,4),pack(0,0,3,4),pack(0,1,3,4),pack(0,3,2,4)]))
    # Mark a second actual source for 2, instead of 0; only presence determines categories.
    f["outgoing"][1,0] = 3.
    result = reasons(h,4,f,np.array([True,False,False,False,False]))
    assert result==dict(same=1,others=1,buyer_pause=2,both_pause=0,seller_pause=1)
    f["outgoing"][1,0] = 0.
    result = reasons(h,4,f,np.array([True,True,False,False,False]))
    assert result==dict(same=2,others=0,buyer_pause=1,both_pause=1,seller_pause=1)
    with pytest.raises(ValueError):
        reasons(h,4,f,np.ones_like(h,bool))


def test_many_sources_do_not_multiply_one_buyers_drawdown_and_production_offsets_sales():
    initial = np.array([[11.,1.],[2.,4.],[1.,2.]])
    limit = np.full_like(initial,4.)
    keys = np.array([pack(0,1,0,3),pack(0,2,0,3),pack(1,0,1,3)])
    f = {k:np.zeros_like(initial) for k in ("outgoing","incoming","production")}
    f["outgoing"][0,0]=8.
    f["production"][0,0]=2.
    f["incoming"][1,1]=1.
    final = initial+f["production"]+f["incoming"]-f["outgoing"]
    report = receipt_profile(keys,initial,limit,final,f)
    assert report["all"]["all"]["count"]==2
    group = report["above"]["pause_send_draw"]
    assert group["count"]==1 and group["minimum_stock_sent"]==6.
    assert report["other"]["pause"]["count"]==0

def test_cancellation_of_two_large_needs_never_removes_physical_consumption():
    from scripts.price_drawdown import physical_use, booking_error

    base = np.array([[9.]],np.float32)
    target = np.array([[87095.375]],np.float32)
    skill = np.ones_like(base)
    stock = np.zeros_like(base,dtype=float)
    t = {k:v[:0] for k,v in example().items()}
    t["inventory"] = np.empty(0,bool)
    amount = np.float32(298.4710693359375)
    physical = physical_use(stock,skill,target,base,t,amount)
    np.testing.assert_array_equal(physical,[[amount]])
    recorded = target.astype(float)-(target-amount)
    assert recorded[0,0]==298.46875
    flow = dict(production=physical,consumption=physical,incoming=stock,outgoing=stock,spoilage=stock)
    assert balance(stock,stock,flow)==0
    with pytest.raises(ValueError,match="physical"):
        balance(stock,stock,dict(flow,consumption=recorded))
    result = booking_error(flow,recorded,target,base)
    assert result["maximum"]==float(amount)-298.46875
    assert result["affected"]==1 and result["floor_switch"]==0
