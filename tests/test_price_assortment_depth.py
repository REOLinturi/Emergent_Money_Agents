import numpy as np
import pytest

from scripts.price_assortment_depth import fit, pack, partition, read_row, split_row

ROLE = "collector_wholesale"


def route(g, qty, deep, assembled, seen, known, earlier=.02):
    return read_row(g, dict(early=qty,late=qty,strict={ROLE:dict(
        early=earlier*qty,late=assembled,eligible=deep,matched_link=seen,matched_triad=seen,
        matched_link_no_pay=seen,expected_link=.2*seen,established_link=known)}),ROLE,3.+g*g)


def test_absent_long_paths_do_not_prove_a_missing_collecting_role():
    a = pack([route(0,200,0,0,0,0)],False)
    b = pack([route(0,200,20,0,0,0)],False)
    assert a["share"]==b["share"]==0 and a["conditional"] is None
    assert b["conditional"]==0 and b["recurrent"] is None
    assert partition(a,b)==dict(change=0,length=None,role=None)


def test_normalization_before_conditioning_and_additive_split():
    rows = [route(0,100,10,5,1,2),route(1,10,5,5,0,1)]
    a,b = [pack(rows,k) for k in (False,True)]
    assert a["share"]==pytest.approx(10/110)
    assert a["depth"]==pytest.approx(15/110)
    assert a["recurrent"]==pytest.approx(.1)
    assert b["depth"]==pytest.approx(.3)
    assert b["share"]==pytest.approx(.275)
    assert b["conditional"]==pytest.approx(.275/.3)
    assert b["recurrent"]==pytest.approx(.01/.55)
    for d in (a,b):
        assert d["familiar"]>d["recurrent"]>d["reference"]
        assert d["share"]==pytest.approx(d["depth"]*d["conditional"])
    row = split_row(dict(role=ROLE,seed=2131),a,b)
    assert row["role"]==ROLE and row["seed"]==2131
    assert row["length"]+row["role_effect"]==pytest.approx(row["change"])
    diff = partition(a,b)
    assert diff["length"]+diff["role"]==pytest.approx(diff["change"])
    assert partition(b,a)==pytest.approx({k:-v for k,v in diff.items()})


@pytest.mark.parametrize("r",[(0,10,11,0,0,0), (0,100,10,14,0,0), (0,100,12,10,8,2),
                               (0,100,14,0,0,np.nan),(0,0.,0.,0.,0.,0.)])
def test_bad_deliveries_rejected(r):
    with pytest.raises(ValueError):
        route(*r)


def test_forecast_does_not_peek_at_target_observations():
    prior = [route(g,30,10,1+g%3,g%2,1) for g in range(10)]
    high = [route(g,30,10,9,4,5) for g in range(10)]
    low = [route(g,30,10,1,0,0) for g in range(10)]
    a,b = [fit(prior,sample,{}, "role_late")[1][10:] for sample in (high,low)]
    for x,y in zip(a,b,strict=True):
        assert x["test"]!=x["train"]
        assert x.pop("actual")>y.pop("actual")
        assert x==y
    with pytest.raises(ValueError):
        fit(high,low[::-1],{},"role_late")
