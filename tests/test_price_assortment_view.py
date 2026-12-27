import numpy as np
import pytest

from scripts.price_assortment_view import top_frequencies


def test_leader_frequency_and_persistence_have_different_denominators():
    top = np.asarray([[1, 0, 7], [1, 0, 6], [0, 0, 4], [1, 0, 5], [2, 0, 4]])
    qty = np.ones_like(top)
    qty[2, 0] = 0
    qty[:, 1] = 0
    qty[1:, 2] = 0
    g, missing, once = top_frequencies(top, qty)
    assert g == dict(lead_days=4, lead_people=2, lead_frequency=.75, lead_continuity=.5)
    assert missing == dict(lead_days=0, lead_people=0, lead_frequency=None, lead_continuity=None)
    assert once == dict(lead_days=1, lead_people=1, lead_frequency=1., lead_continuity=None)


@pytest.mark.parametrize("top,qty", [
    ([[-1]], [[0]]), ([[10_000]], [[1]]), ([[1.5]], [[2]]),
    ([[0]], [[float('inf')]]), ([[2]], [[-3]]), ([[1, 2]], [[1]]),
])
def test_bad_production_windows(top,qty):
    with pytest.raises(ValueError):
        top_frequencies(np.asarray(top), np.asarray(qty))


def test_accounts_are_matched_to_a_specific_provenance_and_window():
    from scripts.price_assortment_view import households
    pop = {k:dict(gini=.2,mean=8,median=7,negative=0.)
           for k in ("living","fixed","target","production","assets","spending","income")}
    window = dict(days=100,n=10000,indicators=pop,halves={"living":{"retained_top":.13}},
                  changes={"top":{"up":.33},"bottom":{"up":.6}},
                  balances=dict(day=dict(living=.25,target=.23),short=.01,deep=.005,turnover=.05))
    meta = dict(meta="1",settings="2",summary={"401-500":dict(living_standard_gini=.25,person_mean=7.)})
    source = dict(history="1",manifest="2",windows={"401-500":window})
    assert households(meta,source)["retention"]==.13
    with pytest.raises(ValueError):
        households(meta,{**source,"history":"different"})
    window["days"] = 50
    with pytest.raises(ValueError):
        households(meta,source)


def test_wrong_leader_window_or_mix_of_leaders_is_rejected():
    from scripts.price_assortment_view import limits
    past = [dict(lead_people=7)]
    cols = ("limited_space","limited_time","no_room","no_time","low_ask","lost_priority","other_skill")
    observed = dict(actual=[dict(good=0,time_share=.4,market_share=.3,
                                 **{"cause_"+k:float(k=="limited_time") for k in cols})],
                    fastest=[dict(good=0,time_share=.1,market_share=.025)])
    stamp = dict(history="1",source="folder",native="native",scripts={})
    meta = dict(meta="1",source="folder")
    src = dict(inputs=stamp,persistence=past,observed=dict(results=observed))
    target = dict(goods=[dict(focus=.4,share=.3)])
    limits(target,meta,src,past,"native")
    goods = target["goods"][0]
    assert (goods["cause_limited_time"],goods["fastest_focus"],goods["fastest_share"])==(1.,.1,.025)
    with pytest.raises(ValueError):
        limits(target,meta,src,[],"native")
    observed["actual"][0]["time_share"]=.1
    with pytest.raises(AssertionError):
        limits(target,meta,src,past,"native")
