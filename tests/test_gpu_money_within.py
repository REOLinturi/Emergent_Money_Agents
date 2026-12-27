import numpy as np
import pytest

from scripts import gpu_money_within as w


def test_common_time_and_product_levels_do_not_create_a_signal():
    m=np.asarray([[1,0,1],[0,0,1],[1,1,0]],float)
    y=np.array([5,7,8])+np.array([3,5,7])[:,None]
    assert w.within(m,y)==pytest.approx(0.)
    assert w.within(m,y-.17*m)==pytest.approx(-.17)
    assert w.within(np.ones_like(m),y) is None


def test_only_use_eligible_goods_with_both_denominators():
    mask=np.array([[False,True,True],[True,True,False]])
    issued=np.array([[2,1,3],[4,2,4]])
    medium=np.array([[1,0,2],[3,0,1]])
    a=w.split(np.array([True,True,False]),mask,medium,issued)
    assert a['n']==a['higher']==1
    assert a['inside']==.75 and a['outside']==.5


def test_exclude_the_last_day_of_the_boundary_from_prior_signal():
    low=np.zeros((20,2),bool)
    low[6:10,0]=True
    low[8,1]=True
    series=np.ones_like(low,dtype=float)
    series[5,0]=5.
    entry=w.transitions(low,{'probe':series},True)
    assert entry['count']==1 and entry['goods']==1
    assert entry['probe']['up_before']==0
    assert entry['probe']['up_at_boundary']==1
    assert w.transitions(low,{},False)['count']==1
    with pytest.raises(ValueError):
        w.transitions(low,{},True,side=3)


def test_incomplete_or_unmeasured_return_is_not_a_zero():
    with pytest.raises(ValueError):
        w.analyze(dict(money=False))
    with pytest.raises(ValueError):
        w.analyze(dict(money=True,data=dict(windows=[])))
