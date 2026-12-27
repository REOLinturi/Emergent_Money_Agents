import pytest

from scripts.price_assortment_delivery import FLOW, USES, REACH
from scripts.price_assortment_recheck import (CHANNELS, changes, matching_pairs,
                                              source_check, supply_changes)


def test_lot_period_is_complete_and_excludes_warmup():
    ticks = [dict(cycle=t, cells=300000, ghost=int(t<=450), negative=int(t>450),
                  repeated=0, ghost_units=0., minimum=-1.e-6, maximum=2.e-6)
             for t in range(301,501)]
    r = source_check(ticks,30)
    assert r["total"]["cells"] == 60000000 and r["sample"]["cells"] == 15000000
    assert (r["total"]["ghost"], r["sample"]["ghost"]) == (150,0)
    assert r["sample"]["negative_steps"] == r["sample"]["negative"] == 50
    with pytest.raises(ValueError):
        source_check(ticks[:-1]+ticks[:1],30)
    with pytest.raises(ValueError):
        source_check(ticks,100)


def test_unchanged_totals_do_not_mask_substitutions():
    a = dict.fromkeys((*FLOW,*USES,*REACH), 0.)
    b = dict(a, origin_count=1., one=.05)
    v = changes([a,b],[b,a])
    assert v["origin_count"]["total_change"] == 0.
    assert v["origin_count"]["changed"] == 2
    assert v["one"]["absolute"] == .05
    assert v["one"]["above_1e_minus9"] == 2
    with pytest.raises(ValueError):
        changes([a],[dict(a, one=float("nan"))])


def test_pair_identity_must_include_product_role_and_direction():
    lot = dict(sender=12,receiver=21,id=16,past_common=2,previous=3,required=["two_producers"])
    def group(*examples):
        return {k:dict(examples=examples if k==CHANNELS[0] else ()) for k in CHANNELS}
    a = [group(lot),group()]
    b = [group(),group(lot)]
    r = matching_pairs(a,b)
    assert len(r["new"]) == len(r["lost"]) == 1
    assert r["unchanged"] == 0
    assert matching_pairs(a,a)["unchanged"] == 1
    assert len(matching_pairs(a,[group(dict(lot,previous=4)),group()])["changed"]) == 1
    with pytest.raises(ValueError):
        matching_pairs([group(lot,lot)],b)


def test_suppliers_count_people_and_product_cells_not_previous_quantity():
    row = dict.fromkeys(("people","active","outside","direct_only","indirect_only",
                         "multiple","both","direct_users"),1)
    x = [{"small":dict(row,previous=10.125,outside=.5)}]
    y = [{"small":dict(row,previous=8.3125,outside=0)}]
    r = supply_changes(x,y)["small"]
    assert "previous" not in r and r["active"]["changed"] == 0
    assert r["outside"]["maximum"] == .5
