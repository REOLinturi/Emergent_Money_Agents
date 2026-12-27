from itertools import combinations

import numpy as np
import pytest

from scripts.price_assortment_access import (KINDS, random_contacts, pools, coverage,
                                             network, stages, with_origins)


@pytest.mark.parametrize("k", [1,3,5])
def test_random_list_excludes_self_and_counts_only_distinct_sources(k):
    population = set(range(6))
    for providers in range(7):
        for threshold in (1,3,6):
            choices = [sum(x<providers for x in ids)>=threshold
                       for ego in population for ids in combinations(population-{ego},k)]
            assert random_contacts(6,providers,k,threshold) == sum(choices)/len(choices)
    assert random_contacts(10000,1,100,1)==.01
    assert random_contacts(10000,2,100,3)==0.


def test_supply_gate_strict_on_opening_balance_and_private_role():
    f = np.float32
    base = np.array([[1.,4.],[1.,4.]],f)
    above = np.nextafter(6.,np.inf)
    d = pools(np.array([[6.,11.],[above,12.]]),base,np.array([4.,6.],f),np.array([2.,2.],f),
              np.array([[12,11],[11,10]]))
    assert d["producers"].sum()==1 and not d["makers"].any()
    assert d["merchants"].sum()==d["both"].sum()==1
    assert d["any"].sum()==2 and d["any"][1,1]


@pytest.mark.parametrize("ids", [ [[1,1],[2,0],[1,0]], [[0],[0],[0]], [[1],[-1],[0]], [[1],[2],[3]] ])
def test_opening_lists_must_be_simple_and_full(ids):
    with pytest.raises(ValueError):
        network(np.array(ids))


def test_contact_opportunity_is_not_self_sufficiency_or_double_counted():
    n = 10
    friends = (np.arange(n)[:,None]+np.arange(1,4))%n
    masks = {key:np.zeros((n,2),bool) for key in KINDS}
    masks["producers"][:3,0] = masks["makers"][:3,0] = True
    masks["merchants"][0,1] = True
    masks["any"][:] = masks["both"][:] = masks["makers"]|masks["merchants"]
    products,rows = coverage(masks,friends,np.arange(n))
    offers = [v for v in products if v["kind"]=="both"]
    assert offers[1]["one"]==.3 and offers[1]["own_only"]==.1 and offers[1]["empty"]==.6
    assert offers[0]["three"]==.1
    entry = next(v for v in rows if v["kind"]=="both" and v["group"]=="all")
    assert entry["missing_self"]<entry["missing"]
    assert entry["trader_only"]==pytest.approx(.3)
    assert entry["complete"]==pytest.approx(.3)


def costs(s,g):
    batches = dict(net=0.,origin=0.,load_net=0.,load_sum=0.,cost_sum=0.,larger=0.)
    return dict(costs=dict(**{key:dict(net=g,source=s) for key in ("direct","one","two","long")},
                           pooled=batches,other=batches))


def test_pooling_before_dividing_does_not_equal_per_product_average():
    parts = [costs(100,50),costs(900,900)]
    assert stages(parts,False)["tce_long"]==pytest.approx(.05)
    assert stages(parts,True)["tce_long"]==.25
    assert stages(parts,False)["tce_pooled"] is None
    with pytest.raises(ValueError):
        stages([costs(1,2)],True)


def test_the_effective_number_of_origins_is_not_a_headcount():
    step = dict(three=4,effective=1,available=2,any=7)
    line = dict(people=10,slots=30,origins=5,opportunity=6,opportunity_eff=2,
                arrived=step,sent=step,forward=step)
    observed = with_origins([dict(local=line)],10,3)[0]
    assert observed["forward_three"]==.4 and observed["forward_effective"]==.1
    step["effective"]=5
    with pytest.raises(ValueError):
        with_origins([dict(local=line)],10,3)
