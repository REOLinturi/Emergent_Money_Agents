from copy import deepcopy

import pytest

from scripts.price_assortment_links import (CHANNELS, BOUND_FIELDS, SCOPES, breadth,
                                            transfer_dates, enumerate_links, persistence)


def test_direction_uses_both_legs_and_day_boundaries():
    counts = [0]*200
    counts[0], counts[150], counts[-1] = 2,1,1
    find = transfer_dates(4,counts)
    assert [find(i) for i in range(1,9)] == [301]*4+[451,451,500,500]
    for i in (0,9):
        with pytest.raises(ValueError):
            find(i)
    with pytest.raises(ValueError):
        transfer_dates(5,counts)
    with pytest.raises(ValueError):
        transfer_dates(4,counts[:-1])


def case():
    zero = {k:0 for k in BOUND_FIELDS[1:]}
    a = dict(count=0,net=0.,links=0,**zero)
    counts = {scope:deepcopy(a) for scope in SCOPES}
    data = {k:dict(examples=[],counts=deepcopy(counts)) for k in CHANNELS}
    first = data[CHANNELS[0]]
    first["examples"].append(dict(id=9,sender=2,receiver=4,net=13.,gross=14.,previous=2,
                                   past_common=1,required=["two_sellers"],fifo=11.,lifo=12.))
    for k in SCOPES:
        first["counts"][k].update(count=1,links=1,net=13.,two_sellers=1)
    return data


def test_span_is_per_relationship_not_per_transaction():
    x,y = case(),case()
    y[CHANNELS[0]]["examples"][0].update(id=7,previous=3,receiver=3)
    dates = {2:452,3:475,7:476,9:499}
    a,b = enumerate_links([x,y],dates.get,8)
    q = persistence([a,b,a,dict(a,late=500,span=48,id=10)])
    assert q["count"] == 4 and q["links"]["n"] == 2 and q["senders"]["n"] == 1
    assert q["repeated_late_days"] == q["span25"] == q["span40"] == 1
    assert q["span_max"] == 48 and q["span_median"] == 24.5
    assert q["links"]["effective"] == pytest.approx(1.6)
    assert q["goods"]["largest"] == .75 and q["witness"]["good"]==0


def test_repeated_peer_need_not_have_one_common_prior_transfer():
    x = case()
    r = x[CHANNELS[0]]
    r["examples"][0].update(previous=None,past_common=0)
    r["counts"][SCOPES[1]].update(count=0,links=0,net=0.,two_sellers=0)
    rows = enumerate_links([x],lambda k:499,7)
    assert len(rows)==1 and rows[0]["span"] is None
    assert persistence(rows)["prior_links"] == 0
    assert persistence(rows)["span_median"] is None
    assert breadth([])==dict(n=0,effective=None,largest=None)


def test_rejects_reused_legs_different_products_and_invalid_prior_period():
    x = case()
    with pytest.raises(ValueError,match="different links"):
        enumerate_links([x,x],{2:454,9:479}.get,7)
    with pytest.raises(ValueError,match="window"):
        enumerate_links([x],{2:476,9:481}.get,7)
    x[CHANNELS[0]]["examples"][0]["required"].append("two_producers")
    with pytest.raises(ValueError,match="membership"):
        enumerate_links([x],{2:454,9:479}.get,7)
