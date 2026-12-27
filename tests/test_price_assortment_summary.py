from dataclasses import asdict

import numpy as np
import pytest

from scripts.price_assortment_summary import by_group, categories, compare, leadership, validate, phase_keys
from scripts.measure_price_cycles import scaled_config
from scripts.run_price_assortment import SOURCES
from scripts.acceptance_history import digest
from pathlib import Path


def test_catalogue_groups_have_a_common_cut_and_a_relative_cut():
    for m, n in ((30,8),(100,25)):
        g = categories(m)
        assert list(g["rare"])+list(g["other"]) == list(range(m))
        assert len(g["rare"]) == n
        assert list(g["eight"]) == list(range(8))
        assert list(g["last"]) == [m-1]
    with pytest.raises(ValueError):
        categories(31)


def test_ties_and_no_purchase_are_not_changing_leaders():
    v = leadership(np.array([[0,2],[0,2],[0,0],[1,1],[9,1],[0,2]]))
    assert (v["pooled"], v["leaders"], v["switched"],v["adjacent"]) == ([0],[1,3],1,2)
    assert (v["observed"],v["sole"],v["tied"]) == (5,4,1)
    assert leadership(np.zeros((10,2)))["daily_top"] is None
    with pytest.raises(ValueError):
        leadership(np.array([[-1.,2.]]))


def test_allocation_and_market_share_are_not_synonyms():
    d = {k:np.ones((2,2)) for k in ("active", "effective", "speed", "merchants", "pay", "output",
                                    "gross", "consumption", "losses", "inventory", "spoilage")}
    d["share"] = np.array([[1.,.2],[0.,.1]])
    d["focus"] = np.array([[.03,.96],[0.,.91]])
    d["output"][1,0] = 0.
    d["consumption"][0,0] = 2.
    a,b,c = (by_group(d,k) for k in ([0],[1],range(2)))
    assert a["share"] == 1 and a["focus"] == .03 and a["produced"] == 1
    assert b["focus90"] == 1 and b["share"] == pytest.approx(.15)
    assert c["flow_per_use"] == pytest.approx((2/3+1)/2)
    assert "value_share" not in a
    assert a["payment_share"] == b["payment_share"] == .5


def test_same_seed_and_no_network_truncation():
    c = scaled_config(2129,"buffer-hold",10000,100,100)
    meta = dict(config=asdict(c),start=0,end=500,seed=2129,arm="buffer-hold",
                native="abc",workers=8,scripts={k:digest(Path("scripts")/k) for k in SOURCES})
    assert validate(meta,100,2129,"buffer-hold","abc") == 338350
    meta["config"]["active_acquaintances"] = 24
    with pytest.raises(ValueError):
        validate(meta,100,2129,"buffer-hold","abc")


def test_cross_catalogue_comparison_excludes_unscaled_quantity():
    a = dict(goods=30,summary={"half":dict(real_units=5., person_median=2.)})
    b = dict(goods=100,summary={"half":dict(real_units=1000., person_median=3.)})
    assert compare(a,b) == {"half":dict(person_median=1.)}

def test_supplement_never_replaces_observed_fields():
    from scripts.price_assortment_supplement import augment
    mask = np.array([True,False,False,False])
    before = dict(cycle=12,products={"pay":[2,0,1,0]},
                  prices=dict(consume=3,rare_consume=2,used=2,used_rare=1,
                              diverse=1,diverse_rare=1,consumption_value=24.,rare_value=19.))
    extra = dict(cycle=12,pay_value=[19.,0,5.,0],pay_people=[1,0,1,0],
                 pay_pairs=[2,0,1,0],pay_diverse=[1,0,0,0])
    after = augment(before,extra,mask)
    assert after["products"]["pay"] == before["products"]["pay"]
    assert after["products"]["pay_people"] == extra["pay_people"]
    assert "pay_people" not in before["products"]
    with pytest.raises(ValueError):
        augment(before,{**extra,"cycle":11},mask)
    with pytest.raises(ValueError):
        augment(after,extra,mask)
    with pytest.raises(ValueError):
        augment(before,{**extra,"pay_pairs":[1,0,1,0]},mask)


def test_only_threshold_keys_change_to_match_json_reference():
    counts = {5:{"drops":3}, 10:{"drops":1}, 20:{"drops":0}}
    measured = dict(phases={"10_0":dict(counts=counts,worst=.13)},settled=100)
    expected = dict(phases={"10_0":dict(counts={"5":{"drops":3},"10":{"drops":1},
                                                "20":{"drops":0}},worst=.13)},settled=100)
    assert phase_keys(measured) == expected
    assert 5 in measured["phases"]["10_0"]["counts"]
    counts[5]["drops"] += 1
    assert phase_keys(measured) != expected
    counts["10"] = counts[10]
    with pytest.raises(ValueError,match="thresholds"):
        phase_keys(measured)
