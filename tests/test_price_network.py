from types import SimpleNamespace

import numpy as np
import pytest

from scripts.price_network_accounts import account, symmetric_edges
from scripts.run_price_network import Case, PAIRS, assign, cases, cutoffs, put_arrays
from scripts.trace_inventory_circulation import TRADE


def scenario():
    # A takes two units net of good 0 for four gross of good 1.
    t = np.zeros(1, dtype=TRADE)
    t[0]["peer"], t[0]["y"] = 1, 1
    t[0]["x_net"], t[0]["x_gross"] = 2., 3.
    t[0]["y_net"], t[0]["y_gross"] = 3., 4.
    c = SimpleNamespace(basic_round_elastic=True,legacy_extra_demand_round=False,
                        experimental_consumption_rule="baseline",small_needs_increase=1.05)
    base = np.ones((2,2),dtype=np.float32)
    s = SimpleNamespace(market=SimpleNamespace(previous_elastic_need=base[0], average_price=np.array([1.,2.])),
                        needs_level=base[0],base_need=base, need=base*0, role=base*11,efficiency=base,
                        produced_this_period=np.array([[0,0],[4,2]],dtype=np.float32),
                        spoilage=np.array([[1,0],[0,1]],dtype=np.float32),
                        stock=np.array([[0.,0.],[0.,3.]]))
    return c,s,np.array([[0.,5.],[0.,0.]]),t


def test_income_includes_depletion_and_tce_exactly_once():
    rows, checks = account(*scenario())
    np.testing.assert_array_equal(rows["income"],[-7.,9.])
    np.testing.assert_array_equal(rows["equal_units"],[-3.,5.])
    np.testing.assert_array_equal(rows["net_transfers"],[-6.,3.])
    np.testing.assert_array_equal(rows["production"],[0.,8.])
    np.testing.assert_array_equal(rows["volume"],[1,1])
    assert checks["income"] == checks["output"] - checks["spoiled"] - checks["tce"] == 2.
    assert checks["tce"] == 3.
    c,s,initial,t = scenario()
    s.stock[0,0] = 1.
    with pytest.raises(ValueError,match="Unbalanced"):
        account(c,s,initial,t)


def test_weighted_links_do_not_have_a_barter_direction():
    t = np.zeros(4, dtype=TRADE)
    t["actor"],t["peer"] = [0,1,1,1],[1,0,0,2]
    ids,n = symmetric_edges(t,3)
    np.testing.assert_array_equal(ids,[1,5])
    np.testing.assert_array_equal(n,[3,1])
    t["actor"][0] = 1
    with pytest.raises(ValueError):
        symmetric_edges(t,3)


def test_crossed_draws_restore_same_future_stream():
    group = cases(PAIRS[:1],["buffer-hold"])
    assert len({c.name for c in group}) == 4
    assert len(cases(PAIRS)) == 24
    assert cutoffs(50) == [25,40,50]
    for c in group:
        e = SimpleNamespace(cycle=39,config=c.config(40))
        assign(e,c)
        assert e.config.seed == c.early
        e.cycle = 40
        assign(e,c)
        assert e.config.seed == PAIRS[0][0]
        assert e.config.acquaintances == e.config.active_acquaintances == 100
    e.cycle = 41
    e.config = group[-1].config(1)
    with pytest.raises(ValueError):
        assign(e,group[-1])


def test_recovery_compares_partial_block_instead_of_overwriting(tmp_path):
    p = tmp_path / "outcomes.npz"
    put_arrays(p, dict(x=np.arange(3)))
    put_arrays(p, dict(x=np.arange(3)))
    with pytest.raises(AssertionError):
        put_arrays(p, dict(x=np.arange(3)+1))
    with pytest.raises(ValueError):
        put_arrays(p, dict(y=np.arange(3)))


def test_innate_draws_are_independent_of_contact_seed():
    first = Case("buffer-hold",51,51,51)
    one = first.fresh()
    early = Case("buffer-hold",51,52,51).fresh()
    other = Case("buffer-hold",52,51,51).fresh()
    np.testing.assert_array_equal(one.state.talent_mask,early.state.talent_mask)
    np.testing.assert_array_equal(one.state.efficiency,early.state.efficiency)
    np.testing.assert_array_equal(one.state.stock,other.state.stock)
    assert not np.array_equal(one.state.talent_mask,other.state.talent_mask)
    assert not np.any(one.state.friend_id>=0)
    assert one.config == other.config and early.config.seed == 52


def test_first_draws_use_the_native_stream_before_retry():
    from scripts.price_network_metrics import first_draws, exposure

    n = 3000
    seed = 2129
    contacts = first_draws(seed,n,40)
    mask = (1 << 64) - 1
    for cycle,i in [(1,0),(1,2999),(2,51),(40,1950)]:
        val = (seed + cycle*1_000_003 + 97*i + 17 + 0x9e3779b97f4a7c15) & mask
        val = ((val ^ (val >> 30)) * 0xbf58476d1ce4e5b9) & mask
        val = ((val ^ (val >> 27)) * 0x94d049bb133111eb) & mask
        assert contacts[cycle-1,i] == (val ^ (val >> 31)) % n
    stars = np.zeros((n,2))
    role = exposure(stars,seed,40)
    assert role["invitations"].sum() == np.count_nonzero(contacts != np.arange(n))
    np.testing.assert_array_equal(role["unmatched"],2)
    assert (role["distinct"] <= role["invitations"]).all()


def test_broker_against_triangle_with_same_direct_activity():
    from scripts.price_network_metrics import ties, tiegroups

    # A two-spoke star and a triangle. One isolate is not a broker.
    n = 7
    pairs = np.array([1,2,3*n+4,3*n+5,4*n+5])
    w = np.ones(5)
    x = ties(n,pairs,w,np.eye(n))
    np.testing.assert_array_equal(x["partners"][[0,3]],2)
    np.testing.assert_array_equal(x["trades"][[0,3]],2)
    np.testing.assert_array_equal(x["direct"][[0,3]],.5)
    np.testing.assert_array_equal(x["closure"][[0,3]],[0,1])
    np.testing.assert_array_equal(x["constraint"][[0,3]],[.5,1.125])
    assert x["inactive"].sum() == x["inactive"][6] == 1
    w[1] = 3
    assert ties(n,pairs,w,np.eye(n))["constraint"][0] == pytest.approx(.625)
    assert tiegroups(n,pairs,w,np.arange(n))[0] == pytest.approx(1.75)
    with pytest.raises(ValueError):
        ties(n, pairs*0, w, np.eye(n))
