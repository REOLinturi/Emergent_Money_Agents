import pytest

from scripts.price_assortment_roles import MEASURES, ACCOUNTS, POSITIONS, shares, flows, later_rank


def position(q, top=0.1):
    return dict(total=q, **{k:q*top if k=="living_top" else q*0.1 for k in MEASURES})


def test_distinguishes_volume_and_product_answers():
    cases = [position(1.,.8), position(9.,.1), position(0.)]
    val = shares(cases, False)
    assert (val["observed"], val["n"]) == (2,3)
    assert val["living_top"] == pytest.approx(.17)
    assert shares(cases, True)["living_top"] == pytest.approx(.45)
    for equal in (True, False):
        assert shares([cases[2]], equal)["living_top"] is None


@pytest.mark.parametrize("key,value",[("again",.09), ("income_bottom", .95),
                                       ("assets_top",-1.), ("partners_top",float("nan")),
                                       ("top",.01)])
def test_bad_partition_fails(key, value):
    x = position(1.)
    x[key] = value
    with pytest.raises(ValueError):
        shares([x], True)


def test_same_two_intermediary_flow_as_route_audit():
    rows = [dict(repeat=dict(late=3.,strict=dict(farm_hub=dict(eligible=1.))),
                 who={k:position(q) for k,q in zip(POSITIONS,[3.,2.,1.,2.,3.,2.])}) for _ in range(30)]
    cases = list(flows(rows,30,None))
    assert len(cases) == 72
    for r in cases:
        assert r["living_top"] == pytest.approx(.1)
    rows[-1]["who"]["onward"]["total"] = 2.
    with pytest.raises(AssertionError):
        list(flows(rows,30,None))


def test_career_holds_roles_fixed_and_does_not_count_other_roles_as_people():
    def case(n):
        values = {k+"_"+s:dict(rank=r) for k in ACCOUNTS for s,r in (("early",.5),("later",.6))}
        return dict(n=n,positions=n*2,**values)
    group = dict(any=case(8),none=case(2),collector=case(7),distributor=case(7),wholesaler=case(0))
    rows = {r["role"]:r for r in later_rank(group,10)}
    assert rows["collector"]["income_change"] == pytest.approx(.1)
    assert rows["wholesaler"]["living_rank"] is None
    with pytest.raises(ValueError):
        list(later_rank(group,11))
