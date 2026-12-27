from itertools import product

import pytest

from scripts.price_collection_proof import BASIC, both_bounds, verify


def test_tight_bounds_for_small_samples_with_one_identified_event():
    for n in range(1,6):
        outcomes={}
        for a,b in product(product(range(2),repeat=n),repeat=2):
            for obs in (None,(a[0],b[0])):
                values=outcomes.setdefault((sum(a),sum(b),obs),set())
                values.add(sum(x*y for x,y in zip(a,b,strict=True)))
        for key, possible in outcomes.items():
            assert both_bounds(n,*key)==(min(possible),max(possible))


def test_distinguish_recurring_and_mixed_relay():
    book=dict(population=10,sample=31,end=50,repeat_strict_farm_hub_shipments=5,
              repeat_strict_farm_hub_repeated_shipments=2)
    x={k:0 for k in BASIC}
    path=dict(route=[1,4,0,9],birth=42,use=45,first=50,last=62,parcel_net=2.)
    x.update(sales=4,union=6,pooled=2,repeated=2,pooled_repeat=1,two_producers=2,
             links=2,regular=1,pooled_example=True,repeat_example=True,
             required=["two_producers"],fifo_path=path,
             lifo_path=dict(**path,link=[4,0],serial=52,net=5.,gross=6.),
             fifo_used=4.,lifo_used=4.)
    result=verify(x,book,book,"farm_hub")
    assert result["pooled_repeat_two_producers_min"]==1
    assert result["pooled_repeat_two_producers_max"]==1
    x.update(required=[])
    assert verify(x,book,book,"farm_hub")["pooled_repeat_two_producers_max"]==0
    x["lifo_path"]["serial"]=45
    with pytest.raises(ValueError,match="shipment witness"):
        verify(x,book,book,"farm_hub")


def test_no_shared_shipments_and_invalid_union():
    book=dict(repeat_strict_farm_hub_shipments=1,repeat_strict_farm_hub_repeated_shipments=0)
    x={k:0 for k in BASIC}
    x["union"]=2
    assert verify(x,book,book,"farm_hub")["pooled_two_producers_max"]==0
    with pytest.raises(ValueError,match="Conflicting"):
        verify(dict(x,union=1),book,book,"farm_hub")
    with pytest.raises(ValueError):
        both_bounds(3,3,2,(0,1))
