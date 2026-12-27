import numpy as np
import pytest

from scripts.price_assortment_households import gaps, partners, profiles, transitions
from scripts.price_network_stats import distribution


def direct_gini(x):
    return np.mean(np.abs(x[:,None]-x[None,:]))/(2*x.mean())


@pytest.mark.parametrize("p,l", [([1,1],[1,1]), ([3,5],[2,1]), ([4,4],[3,4]),
                                 ([1,5],[1,1]), ([1,5],[1,5])])
def test_gaps_conserve(p,l):
    d = gaps(p,l)
    assert d["target"] == pytest.approx(direct_gini(np.array(p)))
    assert d["living"] == pytest.approx(direct_gini(np.array(l)))
    assert d["target_term"]+d["gap_term"]+d["reorder_term"] == pytest.approx(d["living"])
    assert d["reorder_term"] >= 0.


def test_rationing_and_reranking_have_distinct_signs():
    assert gaps([1,5],[1,1])["gap_term"]<0.
    assert gaps([1,5],[1,1])["reorder_term"]==0.
    assert gaps([3,5],[2,1])["reorder_term"]>0.


def test_random_with_many_ties():
    rng = np.random.default_rng(413)
    for n in (12,140,1000):
        l = rng.integers(1,8,size=n)
        p = l+rng.integers(0,5,size=n)
        d = gaps(p,l)
        assert d["living"] == pytest.approx(direct_gini(l))
        assert d == pytest.approx(gaps(p[::-1]*100,l[::-1]*100))


@pytest.mark.parametrize("p,l", [([1,1],[1,2]), ([3,5],[2,0]), ([4],[3,4]),
                                 ([1,np.nan],[1,1]), ([1,5],[1,np.inf])])
def test_impossible_accounts(p,l):
    with pytest.raises(ValueError):
        gaps(p,l)


def test_tied_initial_targets_and_extreme_observed_changes():
    x = np.ones(10)*10.
    y = np.array([10.5,9.5,7,10,10]*2)
    d = transitions(x,y,y.clip(max=10))
    assert d["top"] == pytest.approx(d["all"])
    assert d["bottom"] == pytest.approx(d["all"])
    assert d["all"] == pytest.approx(dict(up=.2,steady=.4,trim=.2,cut=.2,
                                       log_change=np.log(y/x).mean(),prior=10,miss=.4,deep=.2))


def test_unique_trading_partner_not_transaction_or_direction():
    x = partners([np.array([1,2,7]),np.array([1,2,6])],4)
    np.testing.assert_array_equal(x,[2,3,2,1])
    for code in (-3,5,4,16):
        with pytest.raises(ValueError):
            partners([np.array([code])],4)


def sample():
    x = np.array([[1.,2.]*5,[2.,1.]*5])
    panel = {k:x for k in ("living","fixed","target","income","assets","volume","production")}
    ref = [dict(living_standard_gini=distribution(v)["gini"], living_standard_mean=v.mean(),
                fixed_basket_living_standard_median=np.median(v)) for v in x]
    sources = dict(order=np.arange(10),contacts40=x[0],talent=x[1])
    return panel,sources,ref


def test_transitory_gap_disappears_for_same_people():
    panel,signals,steps = sample()
    p = profiles(panel,signals,steps)
    assert p["balances"]["person"]["living"] == pytest.approx(0.)
    assert p["balances"]["day"]["living"] == pytest.approx(1/6)
    assert p["balances"]["turnover"] == pytest.approx(1/6)
    assert p["halves"]["living"]["spearman"] == pytest.approx(-1.)
    assert p["relation"]["living"]["fixed"]["rank_corr"] is None
    assert len(p["by_turn"])==5


def test_unweighted_turnover_would_be_biased():
    panel,signals,steps = sample()
    panel["living"] = panel["fixed"] = panel["target"] = x = panel["living"].copy()
    x[1] = 4.
    steps[1].update(living_standard_gini=0.,living_standard_mean=4.,fixed_basket_living_standard_median=4.)
    p = profiles(panel,signals,steps)
    assert p["balances"]["turnover"] == pytest.approx(0.)
    steps[1]["living_standard_mean"] += 1
    with pytest.raises(ValueError,match="Inconsistent"):
        profiles(panel,signals,steps)
