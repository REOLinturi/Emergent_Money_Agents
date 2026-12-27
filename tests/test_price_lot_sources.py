from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.price_chain_events import DIRECT_USE, MADE, OPEN, PAY, SPOIL, STORE, USE
from scripts.price_lot_sources import F, add_movements, forward, spare_batches, trained


def trades(*rows):
    dtype = [("actor", "i4"), ("peer", "i4"), ("x", "i4"), ("y", "i4"),
             ("inventory", "?"), ("x_gross", "f8"), ("x_net", "f8"),
             ("y_gross", "f8"), ("y_net", "f8")]
    return np.array(list(rows), dtype=dtype)


def scenario():
    c = NS(legacy_extra_demand_round=False, basic_round_elastic=True,
           experimental_consumption_rule="baseline", initial_efficiency=1.,
           small_needs_increase=1.05, stock_limit_multiplier=0., stock_spoil_threshold=1.,
           storage_spoilage_rates=lambda: [0., .5], storage_target_multipliers=lambda: [1., 1.],
           cycle_time_budget=0., price_hike=1., switch_time=1.)
    one = np.ones((2, 2), dtype=F)
    limit = np.array([[10., 3.], [30., 10.]], dtype=F)
    pre = dict(stock=np.array([[0., 8.], [20., 0.]]), stock_limit=limit,
               efficiency=one, sales_price=one, purchase_price=one,
               purchase_times=one, period_time_debt=np.zeros(2, dtype=F))
    s = NS(need=one*0., base_need=one, needs_level=one[:,0],
           market=NS(previous_elastic_need=one), talent_mask=one, stock_limit=limit,
           produced_this_period=one*0., time_remaining=np.zeros(2, dtype=F),
           spoilage=np.array([[0., 1.], [0., 0.]], dtype=F),
           stock=np.array([[2., 3.], [14.75, 1.25]]))
    # 0 eats 1 from 1, pays 2 from stock and spoils one unit of good 1.
    # After 1 eats from the shelf, he obtains .75 from 0, paying 3 from stock.
    t = trades((0, 1, 0, 1, False, 1.25, 1., 2., 1.5),
               (1, 0, 1, 0, True, 1., .75, 3., 2.))
    return c, pre, s, t


def test_forward_separates_consumption_spoilage_and_late_receipts():
    c, pre, s, t = scenario()
    before = pre["stock"].copy()
    final = s.stock.copy()
    rows, counts, check = forward(c, pre, s, t, 332, True)
    assert rows["kind"].tolist() == [OPEN, OPEN, USE, DIRECT_USE, PAY, SPOIL,
                                     USE, USE, STORE, STORE]
    assert check["ghost"] == check["negative"] == check["repeated"] == 0
    assert not np.any(rows["kind"] == MADE)
    assert counts["stock"].tolist() == [1., 2.]
    assert counts["direct"].tolist() == [1., 0.]
    assert counts["spoiled"].tolist() == [0., 1.]
    assert counts["production"].tolist() == [0., 0.]
    np.testing.assert_array_equal(pre["stock"], before)
    np.testing.assert_array_equal(s.stock, final)


@pytest.mark.parametrize("field", ["stock", "produced_this_period", "spoilage", "time_remaining"])
def test_forward_rejects_even_one_ulp_of_mutated_state(field):
    c, pre, s, t = scenario()
    a = getattr(s, field)
    a.flat[0] = np.nextafter(a.flat[0], a.dtype.type(np.inf))
    with pytest.raises(AssertionError):
        forward(c, pre, s, t, 451, False)


def test_tiny_second_fill_has_physical_mass_even_if_report_rounds_it_out():
    c, pre, s, _ = scenario()
    c.cycle_time_budget = 400.
    pre["stock"][:] = 1.
    pre["stock"][0,0] = 3.75
    pre["stock_limit"][0,0] = F(36_002_824.)
    pre["efficiency"] = pre["efficiency"].copy()
    pre["efficiency"][0,0] = F(100_000.)
    s.talent_mask = np.array([[1., 0.], [0., 0.]], dtype=F)
    stock, physical, counted, own, left, n = trained(c, pre, s, trades(), 462)
    assert n == 1
    assert physical[0,0] == 36_002_821.25
    assert counted[0,0] == 36_002_820.
    assert own[0,0] == 0.
    assert stock[0,0] == 36_002_824.
    assert 37. < left[0] < 38.


def test_add_movements_interleaves_credits_and_debits():
    # Summing the two flows in separate buckets would lose a small credit.
    stock = np.array([[float(2**54), 0.]])
    add_movements(stock, np.array([0,0]), np.array([0,1]), np.array([2.**54, 2.]),
                  np.array([1,0]), np.array([3., 1.]))
    assert stock.tolist() == [[1., 1.]]
    with pytest.raises(ValueError, match="Negative stock"):
        add_movements(stock, np.array([0]), np.array([1]), np.array([2.]),
                      np.array([0]), np.array([1.]))


def test_untrained_spare_fill_tie_uses_last_good_and_leaves_no_time():
    stock = np.array([[0., .75, 13.]])
    counts = np.zeros_like(stock, dtype=F)
    room = np.array([[5., 5., 20.]], dtype=F)
    bids = np.array([[.5, .5, 1.]], dtype=F)
    selected, left = spare_batches(stock, counts, np.array([7.], dtype=F),
                                   room, bids, np.array([[0., 0., 1.]], dtype=F))
    assert selected.tolist() == [[2.75, 4.25, 0.]]
    np.testing.assert_array_equal(counts, selected)
    assert left[0] == 0.
    assert stock.tolist() == [[2.75, 5., 13.]]
