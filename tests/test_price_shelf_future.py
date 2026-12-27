import numpy as np
import pytest

from scripts.price_shelf_future import FIRST, SPAN, forward_score, select, table
from scripts.price_shelf_memory import EVENTS, FLAGS, compare


def panel(later, failed):
    day = np.array([455,456,496]) + SPAN*later
    first = np.array([True,False,True])
    return dict(day=day, person=np.array([9,9,7]), first=first, cell=np.array([0,5,0]),
                **{k:np.array([failed,False,failed]) for k in EVENTS},
                **{k:first.copy() for k in FLAGS})


def test_future_promotions_use_only_prior_period_and_requested_seed():
    train = {2129:panel(False,False), 2131:panel(False,True)}
    later = {2129:panel(True,True), 2131:panel(True,False)}
    other = forward_score(train,later)
    same = forward_score(train,later,same_seed=True)
    for s, peer in [(2129,2131),(2131,2129)]:
        row = other[str(s)]["first"]["lost"]
        assert row["brier"]["drain_10"] == 0.
        assert row["sample"]==2
        assert same[str(s)]["first"]["lost"]["brier"]["drain_10"]==1.
        assert other[str(s)]["all"]["lost"]==compare(train[peer],later[s],"lost")
    flat = list(table(dict(cases={"30":dict(results=other,same=same)})))
    assert set(r["training"] for r in flat)=={"same","other"}
    assert {r["size"] for r in flat}=={2,3}


@pytest.mark.parametrize("dates", [[454,456,496],[455,456,497],[455,454,496],[456,455,496],[505,506,546]])
def test_rejects_overlaps_missing_lags_and_invalid_event_order(dates):
    a = panel(False,True)
    with pytest.raises(ValueError,match="dates"):
        select(dict(a,day=np.array(dates)),FIRST,False)


@pytest.mark.parametrize("wrong", [[False,True,True],[True,True,True],[True,False,False]])
def test_first_promotion_cannot_be_chosen_by_outcome(wrong):
    a = panel(True,True)
    with pytest.raises(ValueError,match="first"):
        select(dict(a,first=np.array(wrong)),FIRST+SPAN,True)


def test_different_seed_and_future_are_required():
    a = {2129:panel(False,True)}
    with pytest.raises(ValueError,match="design"):
        forward_score(a,a)
    a[2131] = panel(False,True)
    with pytest.raises(ValueError,match="dates"):
        forward_score(a,a)

def test_delivery_sensitivity_preserves_all_original_forecasts_and_actors():
    from scripts.price_shelf_future import class_changes

    old = panel(True,True)
    physical = panel(True,True)
    physical["lost"][:] = [False,True,True]
    assert class_changes(old,physical)["lost"]==dict(first=1,all=2)
    physical["cell"][0]=9
    with pytest.raises(ValueError,match="inputs"):
        class_changes(old,physical)


def test_physical_recheck_keeps_threshold_and_scales_only_roundoff_guard():
    from scripts.price_shelf_future import physical_panel

    p = panel(False,False)
    desired = np.full((SPAN,10),371.)
    raw = desired.copy()
    raw[4,9]+=9.e-6
    raw[5,9]=.99*desired[4,9]
    phys, stats = physical_panel(p,raw,desired)
    assert not phys["lost"].any()
    assert stats["over_absolute"]==1 and stats["relative"]<3.e-8
    raw[5,9] = np.nextafter(raw[5,9],0.)
    raw[49,7] = .7*desired[49,7]
    check,_ = physical_panel(p,raw,desired)
    assert check["lost"].tolist()==[True,False,True]
    assert check["deep"].tolist()==[False,False,True]
    assert not p["lost"].any()
    raw[4,9] += .02
    with pytest.raises(ValueError,match="rounding"):
        physical_panel(p,raw,desired)
    raw[4,9] = np.nan
    with pytest.raises(ValueError,match="deliveries"):
        physical_panel(p,raw,desired)
