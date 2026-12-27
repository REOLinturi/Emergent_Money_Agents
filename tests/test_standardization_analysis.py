import numpy as np
import pytest

from scripts.analyze_standardization import late_products, payment_summary
from scripts.standardization_payments import totals
from scripts.trace_inventory_circulation import TRADE


def test_removing_tce_weight_retains_relative_nonfriction_scores():
    tce = np.tile(np.arange(1., 31.), (2, 1))
    normalized = np.log1p(tce)/np.log(31.)
    goods = {key: np.ones_like(tce) for key in
             ("quantity", "value", "merchant_value", "purity", "merchants", "both_ways", "flow", "stock")}
    goods.update(tce=tce, media=normalized)
    results = late_products(goods)
    assert results["without_tce"]["rare"] == pytest.approx(8/30)
    assert results["media"]["rare"] < 8/30
    tce[0, 0] = 0.
    with pytest.raises(ValueError, match="TCE"):
        late_products(goods)


def test_pooled_payment_counts_distinguish_inventory_first_and_recent_balance():
    t = np.zeros(4, dtype=TRADE)
    t["actor"] = [0, 1, 0, 0]
    t["peer"] = [1, 0, 2, 3]
    t["inventory"][0] = True
    t["x"] = 4
    t["y"] = [1, 2, 9, 18]
    t["y_net"], t["y_gross"], t["x_net"] = 7., 10., 4.
    pay = t[1:]
    r = dict(actor=pay["actor"], peer=pay["peer"], x=pay["x"], y=pay["y"],
             q=pay["x_net"], gross=pay["y_gross"], time=np.ones(3),
             good_best=np.array([0., 0., 1.]), lot_best=np.array([0., 1., 1.]))
    known = np.zeros((4,4), bool)
    media = np.zeros((4,30), bool)
    day1 = totals(r, t, known, media)
    day2 = totals({k: v[:1] for k,v in r.items()}, pay[:1], known, media)
    result = payment_summary([day1, day2])
    assert day1["new"][2] == 0
    assert result["rare"]["shares"]["n"] == .5
    assert result["rare"]["shares"]["unique"] == pytest.approx(2/3)
    assert result["rare"]["shares"]["recent_unique"] == 1.
    assert result["rare"]["loss"] == pytest.approx(.3)
    assert result["g0"]["indispensable"] is None
