from collections import Counter, defaultdict

import numpy as np
import pytest

from scripts.analyze_inventory_circulation import Bound, Ledger, alternating, flag_turn, paired_volume
from scripts.inventory_loss_windows import classify
from emergent_money.state import ROLE_RETAILER


def event(x, y, net=1., peer=1):
    return 0, peer, True, False, x, y, 11, 11, net, 1., 1.2*net, 1.2


def test_dominated_windows_count_each_trade_once_but_keep_profitable_cycles():
    seq = [event(1, 0), event(2, 1), event(0, 2), event(1, 0)]
    assert flag_turn(seq) == (set(range(4)), {3})
    assert not flag_turn(seq[:2] + [event(0, 2, 2.)])[0]
    assert flag_turn([event(1, 0), event(2, 1), event(3, 2), event(0, 3)])[0] == set(range(4))


def test_triangle_can_replace_a_good_already_paid_from_stock():
    stats = Counter()
    classify([event(1, 0), event(0, 2), event(2, 1)], stats)
    assert stats["replace_first"] == 1
    assert stats["replace_only"] == stats["union"] == 6.
    assert stats["closed_minimal"] == 6.
    classify([event(1, 0), event(2, 1), event(0, 2)], stats)
    assert stats["pass_first"] == 1
    assert stats["windows_3"] == 2


def test_loss_can_include_an_unreplaced_good():
    stats = Counter()
    classify([event(1, 0), event(0, 2, .2), event(0, 1, .9)], stats)
    assert stats["windows_3"] == 1
    assert not stats["closed_minimal"]


def test_netting_never_cancels_sales_to_other_partners():
    totals = [defaultdict(float) for _ in range(3)]
    seq = [event(1, 0, 2.), event(0, 1, peer=2), event(0, 1, .5)]
    paired_volume(seq, {2}, totals)
    assert totals[0]["two_way"] == 1.
    assert totals[1]["two_way"] == 2.
    assert totals[0]["two_way_clean"] == totals[1]["two_way_clean"] == 0.


def test_alternation_requires_repeated_opposite_trades_with_the_same_two_peers():
    ab = [event(1, 0), event(0, 1, peer=2)]
    assert alternating(ab*3) == set(range(6))
    assert not alternating(ab + [event(1, 0), event(0, 1, peer=3)])
    assert not alternating([event(1, 0), event(0, 1)]*2)


def ledger(opening, newest=False):
    book = Ledger(np.array(opening, dtype=float).reshape(-1, 1), newest)
    book.stats = [defaultdict(float)]
    return book


def move(book, src, dst, gross, net, turn, *, stored=True, flagged=False, repeated=False):
    book.leg(src, dst, 0, turn+1, gross, net, stored, ROLE_RETAILER,
             turn, 20, flagged, repeated)


@pytest.mark.parametrize("recipient,expected", [(3, 4.), (0, 0.)])
def test_chain_retains_only_four_distinct_agents_and_net_delivery(recipient, expected):
    book = ledger([10, 0, 0, 0])
    move(book, 0, 1, 10., 8., 1)
    move(book, 1, 2, 8., 6., 2)
    move(book, 2, recipient, 6., 4., 3, stored=False)
    s = book.stats[0]
    assert s["third"] == 10.
    assert s["strict"] == 6.
    assert s["four_distinct"] == expected
    assert s["third_to_use"] == 4.
    assert sum(book.amounts) == 0.


def test_fifo_and_lifo_differ_when_previous_stock_can_cover_the_sale():
    for newest in (False, True):
        book = ledger([4, 5, 0], newest)
        move(book, 0, 1, 4., 4., 1)
        move(book, 1, 2, 5., 5., 1)
        assert book.stats[0]["third_same_turn"] == (4. if newest else 0.)
        assert book.stats[0]["strict"] == 0.


def test_fate_is_recorded_on_the_original_receipt_including_unsold_and_tce():
    book = ledger([9, 0, 0])
    move(book, 0, 1, 9., 9., 1)
    original = book.stats[0]
    book.stats = [defaultdict(float)]
    book.take(1, 2., phase=0)
    book.take(1, 1., phase=5)
    book.leg(1, 2, 0, 4, 5., 4., True, ROLE_RETAILER, 2, 21, False, False)
    book.finish()
    assert original["stored_in"] == 9.
    assert original["used"] == 2.
    assert original["spoiled"] == original["held"] == original["forward_tce"] == 1.
    assert original["onward_later"] == original["onward"] == 4.
    assert book.stats[0]["held"] == 4.


def test_suspect_source_and_return_are_not_counted_as_third_party():
    book = ledger([8, 0, 0])
    move(book, 0, 1, 4., 4., 1, flagged=True)
    move(book, 0, 1, 4., 4., 1)
    move(book, 1, 2, 4., 4., 2)
    move(book, 1, 0, 4., 4., 2)
    assert book.stats[0]["from_loss_window"] == book.stats[0]["returned"] == 4.
    assert book.stats[0]["third"] == 0.


def test_lower_bound_credits_own_supply_flagged_and_same_partner_receipts_once():
    bound = Bound(np.array([[6.], [2.], [2.]]))
    bound.send(0, 1, 0, 5., True, False)
    bound.send(2, 1, 0, 2., True, False)
    bound.send(0, 1, 0, 1., True, True)
    bound.send(1, 2, 0, 2., True, False)
    bound.send(1, 2, 0, 5., True, False)
    assert bound.minimum()[0] == 2.
