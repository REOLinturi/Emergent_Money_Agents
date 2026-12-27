import hashlib
import json

import numpy as np
import pytest

from scripts.compare_price_chains import ALL, FIELDS, compare_data
from scripts.price_chain_indices import (GROUPS, MEASURES, RULES, evaluate, read_prices,
                                         weight_sets)
from scripts.price_distribution_page import weighted


def panels():
    rows, prices = [], {}
    for i, policy in enumerate(RULES):
        price = [0.25, 4.0][i]
        costs = [price]*15 + [1./price]*15
        prices[3000, policy, 2129, 61, 80] = dict(start=40, prices=costs, base=[1.]*30)
        for book in ("fifo", "lifo"):
            units = np.r_[np.full(15, 3. if i == 0 else 1.), np.full(15, 1. if i == 0 else 3.)]
            rates = np.r_[np.ones(15), np.zeros(15)]
            for group, (start, end) in GROUPS.items():
                view = slice(start, end)
                volume = units[view].sum()
                rate = np.average(rates[view], weights=units[view])
                rows.append(dict(population=3000, policy=policy, seed=2129, sample=61, end=80,
                                 order=book, group=group, traced=volume, total=volume,
                                 **{k: rate for k in set(MEASURES).union(FIELDS, ALL)}))
    return rows, prices


def test_a_pure_mix_shift_cannot_be_a_change_in_collection():
    rows, prices = panels()
    results = evaluate(rows, prices)
    a, b = [v["values"] for v in results if v["group"] == "all" and v["order"] == "fifo"]
    for field in ("farm_hub", "collector_wholesale"):
        assert a["units"][field] == pytest.approx(.75)
        assert b["units"][field] == pytest.approx(.25)
        assert a["cost"][field] == pytest.approx((3*.25)/(3*.25+1*4.))
        for w in ("equal", "common_basket"):
            assert a[w][field] == b[w][field] == pytest.approx(.5)
        for v in (a, b):
            assert v["common_cost"][field] == v["units"][field]
    pair, = compare_data(rows).values()
    assert (pair["policy"], pair["second_policy"]) == RULES
    rate = pair["averages"]["all"]["farm_hub"]
    assert rate["within"] == pytest.approx(0.)
    assert rate["mix"] == pytest.approx(-.5)


def test_common_costs_require_both_rules_same_basket_and_same_period():
    rows, prices = panels()
    prices[next(iter(prices))]["start"] = 30
    with pytest.raises(ValueError, match="Incompatible"):
        evaluate(rows, prices)
    first, _ = prices
    one = evaluate([r for r in rows if r["policy"] == first[1]], {first: prices[first]})
    assert all(v["values"].keys() == {"units", "equal", "cost"} for v in one)


def test_incomplete_or_corrupted_books_do_not_enter_the_report():
    rows, prices = panels()
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(rows+rows[:1], prices)
    with pytest.raises(ValueError, match="Incomplete"):
        evaluate(rows[:-1], prices)
    with pytest.raises(ValueError, match="Mismatched"):
        evaluate([r for r in rows if r["order"] == "fifo"], prices)
    rows[0]["farm_hub"] = .9
    with pytest.raises(ValueError, match="reconstruct"):
        evaluate(rows, prices)
    with pytest.raises(ValueError, match="positive"):
        weight_sets([0, 3], [1, 2], None, [1, 2])
    with pytest.raises(ValueError, match="Invalid common"):
        weight_sets([2, 3], [1, 2], [1, np.nan], [1, 2])


def test_checkpoint_and_report_cannot_be_substituted(tmp_path):
    p = tmp_path / "checkpoint_latest.npz"
    np.savez(p, state__market__average_price=np.arange(1., 31.),
             state__base_need=np.tile(np.arange(1., 31.)**2, (2,1)))
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    costs, need = read_prices(p, sha, 2)
    assert costs[-1] == 30. and need[-1] == 900.
    with pytest.raises(ValueError, match="Wrong opening"):
        read_prices(p, "wrong", 2)
    with pytest.raises(ValueError, match="Incorrect price"):
        read_prices(p, sha, 3)
    f = tmp_path/"weights.json"
    f.write_text(json.dumps({"source": "not-the-right-hash"}))
    with pytest.raises(ValueError, match="another report"):
        weighted(p, f, [])


def test_population_contrast_cannot_pool_disagreeing_seeds_or_books():
    from scripts.price_chain_scale import contrasts, summarize, SEEDS, SIZES
    example = np.array([[[.4,.4],[.6,.6]], [[.45,.5],[.55,.55]]])
    a = summarize(example)
    assert a["direction"] == "mixed"
    assert a["delta_2129"] == pytest.approx(.075)
    assert a["delta_2131"] == pytest.approx(-.05)
    assert a["seed_gap_small"] == pytest.approx(.2)
    assert a["mean_delta"] == pytest.approx(.0125)
    assert summarize([[[1.,2.],[2.,4.]], [[2.,4.],[4.,5.]]])["direction"] == "up"
    with pytest.raises(ValueError):
        summarize(example[:,:,:1])
    rows, prices = panels()
    p = [(n,s) for n in SIZES for s in SEEDS]
    data = [dict(r,seed=s,population=n) for n,s in p for r in rows]
    costs = {(n,k[1],s,*k[3:]):v for n,s in p for k,v in prices.items()}
    for row in contrasts(data,costs):
        assert row["direction"] == "flat"
    with pytest.raises(ValueError,match="opening date"):
        contrasts(data,prices)
