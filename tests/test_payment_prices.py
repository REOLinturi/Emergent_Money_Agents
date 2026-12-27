import numpy as np

from scripts.payment_prices import F, prices, sold_through, viable, window_quotes


def test_own_vs_peer_valuation_and_two_sided_friction():
    # A payment valued less by the peer can still buy a sufficiently cheap X.
    ask = np.array([1.,1.,1.,1.2],dtype=F)
    one = np.ones_like(ask)
    bid = np.array([2.,1.,1.4,1.4],dtype=F)
    ok = viable(ask,bid,one,np.array([.8,1.,1.,1.],dtype=F),.9*one,.9*one,
                10*one,10*one,10*one,10*one)
    assert ok.tolist() == [True,False,True,False]


def test_room_can_be_too_small_after_repricing():
    ask = np.array([1.,.5],dtype=F)
    one = np.ones_like(ask)
    ok = viable(ask,2*one,one,one,one,one,10*one,10*one,1.5*one,10*one)
    assert ok.tolist() == [True,False]


def test_sale_count_does_not_override_stock_or_turn_boundary():
    sold = np.array([[1.,2.,1.,1.]],dtype=F)
    zero = np.zeros_like(sold)
    assert sold_through(sold,zero).all()
    d = dict(closed=zero, spoilage=zero, floor=sold, limit=sold, efficiency=sold,
             ask=sold*0+1., role=np.full_like(sold,11))
    nxt = dict(role=np.full_like(sold,11), ask=np.array([[1.,1.3,1.3,1./.95]],dtype=F),
               efficiency=np.array([[2.,2.,2.,1.]],dtype=F))
    prev = dict(count=np.array([[0,0,1,0]]),sold=zero,bought=3*sold,
                value=np.array([[0.,0.,1.,0.]]),top=np.array([[0.,0.,1.,0.]]))
    cur = dict(count=sold.astype(int),sold=sold,bought=zero,
               value=np.array([[2.,3.,2.,1.]]),top=np.array([[2.,2.,2.,1.]]))
    r = prices(d,nxt,prev,cur)
    assert r["learned"].tolist() == [[False,True,True,False]]
    assert r["floor_only"].tolist() == [[False,False,False,True]]
    assert r["mismatch"].tolist() == [[False,True,True,False]]
    assert r["depends"].tolist() == [[False,True,True,False]]


def test_window_uses_one_vote_per_period_and_consistent_flow_gate():
    base = np.ones(2,dtype=F)
    silent = dict(value=base*0,count=base*0)
    now = dict(sold=base*2,bought=np.array([0.,3.]),count=base*2,value=base*4)
    flags = dict(base=base,blend=np.ones(2,bool),missed=np.zeros(2,bool))
    out = window_quotes([silent,silent,silent,now],flags,dict(ask=base*1.3,bid=base*.9))
    np.testing.assert_allclose(out["w4"],[1.3,1.])
    np.testing.assert_allclose(out["period2"],[1.15,1.])
    np.testing.assert_allclose(out["period4"],[1.075,1.])
    np.testing.assert_allclose(out["confirmed"],[1.,1.])
