from io import BytesIO
import struct

import numpy as np
import pytest

from scripts.price_chain_events import DETAIL, EVENT, MADE, OPEN, PAYMENT, STORE, UNKNOWN, LONG, RETURN
from scripts.price_supplier_routes import delivery, production, weights, group_rates, validate


def test_ties_across_both_cutoffs_and_unseen_suppliers():
    w=weights(np.array([1.,2.,2.,2.,2.,0.]))
    assert w["small"]==pytest.approx([1.,.375,.375,.375,.375,0.])
    assert w["middle"]==pytest.approx([0.,.5,.5,.5,.5,0.])
    assert w["large"]==pytest.approx([0.,.125,.125,.125,.125,0.])
    assert w["inactive"]==pytest.approx([0.,0.,0.,0.,0.,1.])
    a=weights(np.zeros(4))
    assert np.all(a["inactive"]==1.)
    with pytest.raises(ValueError):
        weights(np.array([1.,-1.]))


def test_stock_output_is_not_receipts_or_opening():
    f=BytesIO(struct.pack("<4s5I",b"DCH2",2,1,1,2,3))
    f.seek(0,2)
    for i, events in enumerate([[(0,0,0,OPEN,11.,11.)],
                                [(0,1,0,STORE,3.,2.),(1,1,0,MADE,2.,2.)],
                                [(1,1,0,MADE,4.,4.),(1,1,0,MADE,1.,1.)]],1):
        f.write(struct.pack("<II",i,len(events)))
        f.write(np.asarray(events,dtype=EVENT).tobytes())
        f.write(np.zeros(2,dtype="<f8").tobytes())
    made=production(f,2,1,2,2,3)
    np.testing.assert_array_equal(made[:,:,0],[[0.,2.],[0.,5.]])
    f.seek(-1,2)
    f.truncate()
    with pytest.raises(ValueError,match="Partial"):
        production(f,2,1,2,2,3)


def lots(routes):
    rec=np.zeros(len(routes),DETAIL)
    for j,path in enumerate(routes):
        rec["route"][j,:len(path)]=path
        rec["length"][j]=len(path)
        rec["qty"][j]=1.
        rec["birth"][j]=478
        rec["tick"][j]=481
        rec["second"][j]=10+j
        rec["penultimate"][j]=10+j+(len(path)>4)*100
        rec["latest"][j]=1000+j
    return rec


def test_collection_and_wholesale_are_distinct_from_repeated_sales():
    rows=lots([[i,6+i//3,8,9+i%2,11+i] for i in range(6)])
    rows["second"]=[7,7,7,8,8,8]
    made=np.zeros((2,17))
    made[0,:6]=np.arange(6)
    made[1,:6]=1.
    result=delivery(rows,made)
    all_goods=result["all"]
    assert all_goods["assembly"]==all_goods["collector_wholesale"]==all_goods["pooled"]==6.
    assert all_goods["farm_hub"]==0.
    assert result["inactive"]["active"]==1.
    assert result["small"]["indirect_only"]==2.5
    assert result["large"]["traced"]==.5
    ref=dict(late=6.,strict=dict(farm_hub=dict(late=0.),collector_wholesale=dict(late=6.)))
    validate(result, ref)
    rows["route"][:3,0]=0
    made[1,0]=3.
    result=delivery(rows,made)
    assert result["all"]["assembly"]==3.
    assert result["all"]["pooled"]==3.
    with pytest.raises(AssertionError):
        validate(result,ref)


def test_direct_sales_own_use_slow_stock_and_returns():
    routes=[[0,4],[0,5],[0,6],[1,4,7],[1,4],[2,4,5],[3]]
    rows=lots(routes+[[0,4]]*4)
    rows["flags"][-4:-1]=[LONG,UNKNOWN,RETURN]
    rows["birth"][-1]=475
    made=np.array([[2.,2.,2.,2.,0.,0.,0.,0.],[3.,2.,2.,1.,0.,0.,0.,0.]])
    out=delivery(rows,made)
    q=out["all"]
    assert q["traced"]==6.
    assert q["direct_multiple"]==3.
    assert q["indirect_only"]==1.
    assert q["direct_only"]==q["both"]==q["multiple"]==1.
    assert q["own"]==q["unallocated"]==1.
    assert out["small"]["production"]==4.
    zero=delivery(rows[:0],made)["all"]
    combined=group_rates([q,zero])
    assert combined["only_direct_equal"]==pytest.approx(1/3)
    assert combined["only_direct_defined"]==1
    assert combined["only_direct"]==pytest.approx(1/3)
    assert combined["production"]==16.
    assert combined["traced_share"]==pytest.approx(6/16)
    made[1,2]=0.
    with pytest.raises(ValueError,match="more units"):
        delivery(rows,made)


def test_self_collecting_wholesaler_and_unequal_volumes():
    records=lots([[i,6,7+i%2,9+i] for i in range(6)])
    made=np.ones((2,15))
    a=delivery(records,made)["all"]
    assert a["farm_hub"]==a["assembly"]==6.
    assert a["collector_wholesale"]==0.
    records["qty"][0]=100.
    made[1,0]=100.
    b=delivery(records,made)["all"]
    assert b["farm_hub"]==b["assembly"]==0.
    assert group_rates([a,b])["farm_hub_share"]==pytest.approx(6/111)
    assert group_rates([a,b])["farm_hub_share_equal"]==.5


def test_payment_leg_exclusion_keeps_route_definitions_and_denominators():
    rows=lots([[i,6,7+i%2,9+i] for i in range(6)]+[[1,12],[2,13,14],[1]])
    rows["flags"][[0,6,7]]=PAYMENT
    made=np.full((2,15),3.)
    a=delivery(rows,made)["all"]
    assert a["farm_hub"]==6.
    assert a["no_pay_farm_hub"]==5.
    r=group_rates([a])
    assert r["marked_among_farm_hub"]==pytest.approx(1/6)
    assert r["no_pay_farm_hub_share"]==5/8
    assert r["marked_among_traced"]==3/8
    assert r["marked_among_collector_wholesale"] is None
    assert r["marked_among_one"]==r["marked_among_direct"]==1.
    with pytest.raises(ValueError,match="Unbalanced payment marks"):
        group_rates([dict(a,marked_pooled=123.)])


def test_paired_contrast_on_common_support_keeps_zero_roles_not_missing_deliveries():
    from scripts.price_supplier_contrasts import paired

    q=np.zeros((5,2,2,2))
    q[0,:,:,0]=.8
    q[1,:,:,1]=.4
    q[2,0,1,1]=.2
    q[2,1,1,0]=.2
    q[3,:,:,0]=.7
    q[3,1,0,1]=np.nan
    r=paired(q)
    assert r["count"]==4 and r["total"]==5
    assert (r["higher"],r["lower"],r["tied"])==(1,1,1)
    assert r["small_minus_large"]==pytest.approx(.1)
    assert r["min_delta"]==pytest.approx(.05)
    assert r["max_delta"]==pytest.approx(.15)
    assert paired(q[3:4])==dict(total=1,count=0)
    with pytest.raises(ValueError):
        paired(q[:,:,:1,:])


def test_small_and_large_contrast_preserves_good_ids():
    from scripts.price_supplier_contrasts import contrasts, METRICS

    class Panel:
        def __getitem__(self,key):
            _,_,seed,_,g,c=key
            if (seed,g,c)==(2129,5,"small"):
                return dict.fromkeys(METRICS,None)
            return dict.fromkeys(METRICS,.25 if c=="small" else .1)
    a=next(t for t in contrasts(Panel()) if t["group"]=="rare")
    assert a["goods"]==[0,1,2,3,4,6,7]
    assert a["higher"]==a["count"]==7
    assert a["small_minus_large"]==pytest.approx(.15)


def test_supplier_panel_uses_matching_chain_content_and_period(tmp_path):
    import json
    from scripts.acceptance_history import digest
    from scripts import price_distribution_page as view

    base="3000_2129_buffer-hold"
    info=dict(consensus=dict(sample=451,end=500,population=3000,policy="buffer-hold",seed=2129),
              extra="channel-A")
    raw={"windows":{base+"_300_150_50":info}}
    indicator=tmp_path/(base+".json")
    ident=dict(channel="channel-B",script=digest(view.Path(view.__file__).with_name(
        "price_supplier_routes.py")))
    doc=dict(identifier=ident,cycles=200)
    indicator.write_text(json.dumps(doc),encoding="utf-8")
    with pytest.raises(ValueError,match="Mismatched"):
        view.supplier_panel(raw,tmp_path)
    ident["channel"]="channel-A"
    sample=delivery(lots([[0,1]]),np.ones((2,2)))
    doc.update(results=dict(fifo=[sample]*30,lifo=[sample]*30))
    indicator.write_text(json.dumps(doc),encoding="utf-8")
    panel=view.supplier_panel(raw,tmp_path)
    assert [w["order"] for w in panel["suppliers"]]==["fifo","lifo"]
    large=panel["suppliers"][1]["series"]["large"]
    assert large[29][panel["supplierKeys"].index("direct")]==pytest.approx(.1)
    info["consensus"]["sample"]=461
    with pytest.raises(ValueError,match="No matching"):
        view.supplier_panel(raw,tmp_path)


def test_supplier_composition_can_reverse_every_product_contrast():
    from scripts.price_supplier_contrasts import separate

    rates = [[.2,.1],[.9,.8]]
    mix = separate(rates, [[9,1],[1,9]])
    assert mix["small"] == pytest.approx(.27)
    assert mix["large"] == pytest.approx(.73)
    assert mix["within"] == pytest.approx(.1)
    assert mix["mix"] == pytest.approx(-.56)
    assert mix["change"] == pytest.approx(sum(mix["within_by_good"])+sum(mix["mix_by_good"]))
    scale = separate(rates, [[18,3],[2,27]])
    assert scale["change"] == pytest.approx(mix["change"])
    for masses in ([[0,0],[1,1]], [[1,2]], [[1,2],[3,np.inf]]):
        with pytest.raises(ValueError):
            separate(rates, masses)


def test_separate_supplier_routes_from_per_producer_counts():
    from scripts.price_supplier_contrasts import components

    class Panel:
        def __getitem__(self,key):
            _,_,_,_,g,c = key
            heavy=(g==1)==(c=="small")
            return dict(traced=9 if heavy else 1, outside=1, direct_clients=g,
                        direct_share=g)
    base = dict(count=2, total=3, goods=[0,1], population=3000, policy="buffer-hold",group="rare")
    people, volume = components(Panel(), [dict(base,field=k)
                                         for k in ("direct_clients","direct_share")])
    assert people["average"]["change"] == 0.
    assert volume["average"]["within"] == 0.
    assert volume["average"]["mix"] == pytest.approx(.8)
    assert volume["goods"] == [0,1] and volume["total"] == 3
    assert len(volume["parts"]) == 4
