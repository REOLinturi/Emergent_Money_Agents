import numpy as np
import pytest

from scripts.price_network_direction import (proposed, invitations, change, lagged, degree,
                                             moments, solve, evaluate, holdout)
from scripts.price_network_metrics import first_draws
from scripts.price_network_stats import tails


def test_new_suitors_and_nonoverlapping_goods_only():
    skill=np.eye(3)
    x=proposed(skill,np.array([0,0,1]),np.array([2,1,0]))
    np.testing.assert_array_equal(x,[[2.,1.],[1.,1.],[0.,0.]])
    with pytest.raises(ValueError):
        proposed(skill,np.array([0,0]),np.array([2,2]))
    values=invitations(np.eye(20),2129)
    draws=first_draws(2129,20,40)
    for k in range(20):
        expected=set(np.where(draws==k)[1])-{k}
        assert values[k,0]==len(expected) and values[k,1]==1.


def test_changes_use_rank_points_per_ten_not_per_person():
    old=np.zeros((6,2))
    new=np.array([[1.,1.],[7.,1.],[8.,2.],[3.,5.],[4.,0.],[8.,1.]])
    x=new[:,1]/new[:,1].std()
    out=change(old,new,dict(target=4.+new[:,0]*.2+x*3.))
    assert out["results"]["target"]["adjusted"]==pytest.approx(2.)
    assert out["results"]["target"]["complement_sd"]==pytest.approx(3.)
    with pytest.raises(ValueError):
        change(old,old,{})
    np.testing.assert_array_equal(degree(np.array([1,2,5]),3),[2,2,2])
    with pytest.raises(ValueError):
        degree(np.array([1,1]),3)


def test_partner_tail_precedes_trade_and_outcome():
    from scripts.run_price_network import PAIRS,cases
    n=20
    key_list="living income equal_units production skill assets retail volume".split()
    s={t:{k:np.arange(n,dtype=float) for k in key_list} for t in (40,100,200,500)}
    # 18 has no counterparties, agents 0 and 1 traded with 19.
    ids=np.array([19,n+19,2*n+3])
    weights=np.array([2.,1.,3.])
    edges={40:(ids,weights),100:(ids,weights)}
    v=np.bincount(np.r_[ids//n,ids%n],np.tile(weights,2),minlength=n)
    s[40]["volume"]=v/40.
    s[100]["volume"]=v/60.
    c=cases([PAIRS[0]])[0]
    skill=np.eye(n)
    first,peers=lagged(c,s,edges,skill)
    top,w=peers["living_top"]
    low,b=peers["living_bottom"]
    assert top[0]==top[1]==low[19]==1.
    assert w[18]==w[19]==b[0]==b[18]==0.
    assert w[0]==b[19]==1.
    s[200]=s[500]=None
    after,p=lagged(c,s,edges,skill)
    for k in first:
        np.testing.assert_array_equal(first[k],after[k])
    for k in peers:
        np.testing.assert_array_equal(peers[k],p[k])


def test_weighted_heldout_groups_do_not_leak_or_reward_fit():
    u=np.linspace(.1,.8,20)
    live=1.-tails(u)
    no=np.empty((len(u),0))
    positive=moments(no,u,live,13.+40.*u)
    negative=moments(no,u,live,13.-40.*u)
    assert evaluate(positive,positive)["relative_gain"]==pytest.approx(1.)
    assert evaluate(positive,negative)["relative_gain"]<0.
    assert solve(moments(u[:,None],u,live,u))[0] is None
    joined=holdout({(0,"a"):positive,(0,"b"):positive,(1,"c"):negative})
    assert joined["b"]["train_slope"]==pytest.approx(-4.)
    assert joined["b"]["observed_slope"]==pytest.approx(4.)
    with pytest.raises(ValueError):
        holdout({(0,"a"):positive})
    with pytest.raises(ValueError):
        moments(no,u,np.zeros_like(u),u)
