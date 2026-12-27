from itertools import permutations

import numpy as np
import pytest

from scripts import price_payment_factors as f


def test_all_replacement_orders():
    y = np.random.default_rng(42).random(16)
    exact = np.zeros(4)
    for order in permutations(range(4)):
        start = 0
        for k in order:
            nxt = start+(1<<k)
            exact[k] += y[nxt]-y[start]
            start = nxt
    np.testing.assert_allclose(f.decompose(y),exact/24,atol=1.e-14)


@pytest.mark.parametrize("factor",f.EFFECTS)
def test_one_element_only(factor):
    p = np.ones((2,4))*10
    size = np.array([[1.,2.,3.,4.]]*2)
    price = np.ones((2,4))*1.5
    if factor=="count":
        p[1,:2] *= 2
    if factor=="mix":
        p[1,:2] = [5.,15.]
    if factor=="batch":
        size[1,0] = 3
    if factor=="valuation":
        price[1,0] *= 2
    u = f.contributions(p,p*size,p*size*price,2)
    assert u["difference"]>0
    assert u[factor]==pytest.approx(u["difference"])
    assert u["rare_"+factor]==pytest.approx(u[factor])
    for k in set(f.EFFECTS)-{factor}:
        assert abs(u[k])<1.e-13


def test_empty_item_does_not_invent_new_price():
    p = np.array([[10,0,10],[0,10,10]])
    value = np.array([[12.,0.,20.],[0.,15.,20.]])
    out=f.contributions(p,p,value,2)
    assert out["added"]==out["removed"]==1
    assert out["difference"]==pytest.approx(out["mix"])
    assert out["valuation"]==0


def test_effects_reverse_and_add():
    rng = np.random.default_rng(100)
    z=[rng.uniform(1,100,size=(2,100)) for _ in range(3)]
    before = f.contributions(*z)
    after = f.contributions(*(x[::-1] for x in z))
    for k in f.TERMS:
        assert before[k]==pytest.approx(-after[k])
    assert sum(before[k] for k in f.EFFECTS)==pytest.approx(before["difference"])
    assert before["rare"]+before["common"]==pytest.approx(before["difference"])


def test_wrong_grid_and_empty_group():
    q = np.ones((2,4))
    with pytest.raises(ValueError):
        f.decompose(np.ones(7))
    with pytest.raises(ValueError):
        f.contributions(q,q,q,4)
    with pytest.raises(ValueError):
        f.factors(q,q,q*0.)
    with pytest.raises(ValueError):
        f.factors(q*0.,q*0.,q*0.)


def test_unshifted_end_and_rebound():
    q = np.ones((30,100))
    q[:10,:25] *= 2.
    data = dict(pay=q,paid=q,pay_value=q)
    events = [dict(peak=dict(last=110),bottom=dict(last=120),rebound=dict(last=130))]
    phases = {str(k):{"rare":{"shares":{"pay_value":(.4 if k==110 else .25)}}}
              for k in (110,120,130)}
    rows,summary=f.compare(data,events,phases)
    assert len(rows)==3
    assert summary["peak_bottom"]["count"]["mean"]==pytest.approx(-.15)
    phases["110"]["rare"]["shares"]["pay_value"]=.25
    with pytest.raises(ValueError):
        f.compare(data,events,phases)
