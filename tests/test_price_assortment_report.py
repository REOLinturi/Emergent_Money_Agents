import pytest

from scripts.price_assortment_report import basket, fresh, POLICIES, SEEDS, BOOKS, categories


def sample(m=30):
    w = dict(plan=12.,living=11.,full=3.,fixed=2.,mix=9.,unfilled=1.,low=[97,3]+[0]*(m-2),
             factor=.21,max_factor=3.0,over_1pct=.37)
    return dict(checks={str(x):dict(people=10000,max_relative=1.e-7) for x in (150,300,450,500)},
                rows=[{}]*400,windows={"401-500":w})


def test_mix_is_not_an_unfulfilled_order():
    row = sample()
    macro = dict(living_standard_median=11.,fixed_basket_living_standard_median=2.)
    evidence = basket(row,macro,30)
    assert (evidence["low"],evidence["days"],evidence["unfilled"]) == (0,97,1.)
    with pytest.raises(ValueError):
        basket(row,macro,100)
    with pytest.raises(AssertionError):
        basket(row,dict(macro,living_standard_median=9.),30)
    row["windows"]["401-500"]["unfilled"] = 9.
    with pytest.raises(AssertionError):
        basket(row,macro,30)


def panels(**cells):
    return [dict(arm=a,seed=s,book=b,goods=m,group=g,weight=w,**cells)
            for a in POLICIES for s in SEEDS for b in BOOKS for m in (30,100)
            for g in categories(m) for w in ("units","equal")]


def test_empty_condition_without_count_is_not_zero():
    data = panels(role="hub",conditional=None,depth=0.,share=0.,recurrent=None,recurrent_mass=0.)
    args = ("role", ["hub"], ["conditional","share"])
    picked = fresh(data,*args)
    assert len(picked)==192
    assert picked["2129_buffer-hold","30","lifo","rare","equal","hub"] == dict(conditional=None,share=0.)
    with pytest.raises(ValueError):
        fresh(data[1:],*args)
    with pytest.raises(ValueError):
        fresh(data+data[:1],*args)
    data[0]["conditional"] = 0.
    with pytest.raises(ValueError):
        fresh(data,*args)


def test_weighted_denominators_are_checked_before_publishing():
    data = panels(role="hub",conditional=.5,depth=.5,share=.25,recurrent=.2,recurrent_mass=.05)
    args = ("role",["hub"],["share"])
    assert len(fresh(data,*args))==192
    data[0]["recurrent_mass"] = .2
    with pytest.raises(AssertionError):
        fresh(data,*args)


def test_role_with_no_deliveries_must_not_suggest_no_previous_activity():
    data = panels(position="onward",observed=0,n=1,again=None)
    args = ("position",["onward"],["again"])
    assert len(fresh(data,*args))==192
    data[0]["again"]=0.
    with pytest.raises(ValueError):
        fresh(data,*args)


def test_supplier_roles_and_expected_coverage_are_not_interchangeable():
    from scripts.price_assortment_report import supply

    states = []
    for day in (300,450,500):
        contacts = [dict(kind=k,group="all",missing=5. if k=="makers" else 3.,
                         complete=.4,trader_only=2.) for k in ("makers","merchants","producers","both","any")]
        products = [dict(kind="makers",good=g,one=.5 if g<10 else 1.,random1=.7,three=.3,random3=.2)
                    for g in range(30)]
        states.append(dict(period=day,contacts=contacts,products=products))
    x = supply(states,30)
    assert x[450]["products"]["rare"]["one"]==.5
    assert x[450]["products"]["all"]["one"]==pytest.approx(25/30)
    with pytest.raises(ValueError,match="Missing market"):
        supply(states[:-1],30)
    states[0]["products"][5]["good"]=0
    with pytest.raises(ValueError,match="Duplicate"):
        supply(states,30)


def test_second_shipment_cannot_be_substituted_by_whole_route():
    from scripts.price_assortment_report import routes, ACCESS

    panels = [dict(dict.fromkeys(ACCESS, .1),seed=s,arm=a,goods=m,group=g,book=b,weight=w,
                   products_pooled=0,tce_load_pooled=None,products_other=1,tce_load_other=.2)
              for s in SEEDS for a in POLICIES for m in (30,100)
              for g in categories(m) for b in BOOKS for w in ("units","equal")]
    index = routes(panels)
    assert len(index) == 192 and next(iter(index.values()))["tce_load_pooled"] is None
    with pytest.raises(ValueError,match="Missing delivery"):
        routes(panels[1:])
    panels[1]["tce_load_pooled"]=0.
    with pytest.raises(ValueError,match="second shipment"):
        routes(panels)
    panels[0]["forward_three"]=.2
    with pytest.raises(ValueError,match="nesting"):
        routes(panels)
