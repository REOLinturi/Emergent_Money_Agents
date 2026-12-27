import numpy as np
import pytest

from scripts.price_chain_events import DETAIL, PAYMENT, RETURN
from scripts.price_chain_repeats import BOUND_FIELDS, overlap, witnesses
from scripts.price_collection_joint import sales, common, select


def sample(offset=0):
    # Six sources, two collectors, one wholesaler, two distributors, six recipients.
    rows = np.zeros(12,dtype=DETAIL)
    for i, t in enumerate(rows):
        j=i%6
        late=i>=6
        s=100*late
        t["route"][:5]=[j,6+j//3,8,9+j%2,11+j]
        t["second"]=s+20+j//3+(0 if late else offset)
        t["first"]=s+1+j
        t["length"]=5
        t["penultimate"]=s+50+j%2
        t["latest"]=s+60+j
        t["birth"]=480 if late else 460
        t["tick"]=t["birth"]+2
        t["qty"]=1.
        t["second_gross"]=4.
        t["second_yield"]=.9
    return rows


def control(x,y):
    agreement, chosen = overlap(x,y)
    agreement.update({k:0 for k in BOUND_FIELDS[1:]})
    if chosen:
        agreement.update(two_sellers=1, two_producers=1,
                         required=["two_sellers","two_producers"],lifo_path=dict(serial=chosen))
    return agreement


def test_same_sale_not_just_familiar_supplier():
    a=sample()
    role="collector_wholesale"
    x=sales(a,17)[role]
    original=witnesses(a,17,451,475)[role]
    for k in original:
        np.testing.assert_array_equal(x[k],original[k])
    assert x["ids"].tolist()==[120,121]
    mask=np.zeros(200,"u1")
    mask[119]=17
    for offset in (0,5):
        y=sales(sample(offset),17)[role]
        ref=control(x,y)
        matches=common(x,y,ref)
        r=select(matches,mask,ref,17)
        assert r["counts"]["pooled_repeat"]["count"]==2
        assert r["counts"]["pooled_repeat"]["two_producers"]==1
        strict=r["counts"]["pooled_same_prior"]
        assert strict["count"]==(2 if offset==0 else 0)
        assert strict["two_producers"]==(1 if offset==0 else 0)
        assert r["examples"][0]["previous"]==(20 if offset==0 else None)
        assert r["examples"][0]["required"]==["two_sellers","two_producers"]


def test_ignore_untraced_supply_and_reject_mismatched_event():
    a=sample()
    a["flags"][6:]=RETURN|PAYMENT
    x=sales(a,17)["collector_wholesale"]
    ref=control(x,x)
    v=select(common(x,x,ref),np.zeros(1,"u1"),ref,17)
    assert v["counts"]["shared"]["count"]==0 and v["examples"]==[]
    with pytest.raises(ValueError,match="prior"):
        common(x,dict(x,old_links=x["old_links"]+1),ref)
    b=sales(sample(),17)["collector_wholesale"]
    meta=control(b,b)
    obs=common(b,b,meta)
    with pytest.raises(ValueError,match="direction"):
        select(obs,np.zeros(10,"u1"),meta,17)
    with pytest.raises(ValueError,match="physical"):
        select(obs,np.zeros(200,"u1"),meta,17)


def test_report_rejects_mismatched_marginals_and_impossible_intersections():
    from scripts.price_distribution_page import joint_counts

    def group(n):
        return dict(count=n,links=min(1,n),two_sellers=n,two_producers=n,three_producers=0)
    scores = dict(shared=group(6),pooled=group(3),repeated=group(4),pooled_repeat=group(2),
                  same_prior=group(3),pooled_same_prior=group(1))
    ref=dict(sales=6,pooled=3,repeated=4,pooled_repeat=2,links=1,two_sellers=6,
             two_producers=6,three_producers=0)
    assert joint_counts(ref,scores)["pooled_same_prior"]==group(1)
    with pytest.raises(ValueError,match="subset"):
        joint_counts(ref,{**scores,"pooled_same_prior":group(3)})
    with pytest.raises(ValueError,match="shared shipment"):
        joint_counts({**ref,"sales":7},scores)
    with pytest.raises(ValueError,match="material"):
        joint_counts(ref,{**scores,"pooled_same_prior":dict(group(1),two_sellers=0)})
