from collections import defaultdict

import numpy as np
import pytest

from scripts.analyze_inventory_circulation import Ledger
from scripts.trace_inventory_diversity import Follow, FATES, COLUMNS
from scripts.analyze_inventory_diversity import balance, breadth, delivery_need, inclusion, outcomes, strata
from scripts.inventory_contacts import connections
from scripts.inventory_countergoods import independent
from emergent_money.state import ROLE_RETAILER


def make_book(opening):
    book = Ledger(np.array(opening, dtype=float).reshape(-1, 1), False, Follow())
    book.stats = [defaultdict(float)]
    return book


def send(book, a, b, q, turn, *, net=None, payment=None, stored=True, repeat=False, cycle=25):
    book.leg(a, b, 0, turn if payment is None else payment, q, net if net is not None else q,
             stored, ROLE_RETAILER, turn, cycle, False, repeat)


def test_partial_receipt_fate_includes_only_its_share_and_excludes_return_to_first_sender():
    book = make_book([4, 6, 0, 0])
    send(book, 0, 2, 4, 1)
    send(book, 1, 2, 6, 2)
    send(book, 2, 3, 10, 3, net=8)
    send(book, 3, 0, 4, 4, net=3, stored=False)
    book.take(3, 2, phase=0)
    book.take(3, 1, phase=5)
    rows = book.observer.close(28)
    # C's onward trade also finishes a separate B->C->D observation.
    np.testing.assert_allclose(rows["q"][rows["b"] == 3], [3.])
    r = rows[rows["b"] == 2]
    np.testing.assert_allclose(r["q"], [3.2, 4.8])
    np.testing.assert_allclose(r["back"], [.375, 0])
    np.testing.assert_allclose(r["onward"], [0, .375])
    np.testing.assert_allclose(r["bridge"], [0, .375])
    np.testing.assert_allclose(r["use"], .25)
    np.testing.assert_allclose(r["tce"], .125)
    np.testing.assert_allclose(sum(r[k] for k in FATES), .875)
    assert not book.observer.pending


@pytest.mark.parametrize("payment,turn,repeat", [(1, 3, False), (2, 3, False), (3, 2, False), (3, 3, True)])
def test_bridge_requires_three_different_countergoods_distinct_adjacent_turns_and_no_repeat(payment, turn, repeat):
    book = make_book([1, 0, 0, 0])
    send(book, 0, 1, 1, 1)
    send(book, 1, 2, 1, 2)
    send(book, 2, 3, 1, turn, payment=payment, repeat=repeat)
    r = book.observer.close(28)
    assert r["bridge"][0] == 0
    assert r["flagged"][0] == repeat
    assert r["to_stock"][0] == (not repeat)


def test_direct_consumption_and_expired_receipt_do_not_get_reassigned():
    book = make_book([3, 0, 0, 0])
    send(book, 0, 1, 3, 1)
    send(book, 1, 2, 1, 2, stored=False)
    send(book, 1, 2, 2, 3)
    r = book.observer.close(28)
    np.testing.assert_array_equal(r["use"], [1., 0.])
    assert not book.observer.pending
    send(book, 2, 3, 2, 4, cycle=29)
    assert not r["onward"].any()


def test_exact_rarefaction_not_replacement():
    assert inclusion(np.array([2]), np.array([4]), 2)[0] == pytest.approx(5/6)


def test_split_rows_are_not_independent_and_intersection_counts_shared_peers():
    r = np.zeros(4, dtype=COLUMNS)
    r["q"] = 1.
    r["in_id"] = [1, 1, 2, 2]
    r["out_id"] = [3, 4, 3, 4]
    r["a"] = [1, 1, 2, 2]
    r["c"] = [3, 4, 3, 4]
    r["paid"] = [1, 1, 2, 2]
    r["obtained"] = [2, 3, 2, 3]
    assert not breadth(r, 3)[0].any()
    valid, stats, mass = breadth(r, 2)
    assert valid.sum() == 1
    assert mass[0] == 4.
    assert stats["peer_out"][0] == 2.
    assert stats["peer_both"][0] == 0.
    assert stats["good_both"][0] == 1.


def test_overlap_removes_unsupported_strata_and_reweights_both_groups():
    groups = np.array([1, 2, 3, 1, 2])
    overlap, (a, b) = balance(groups, np.array([1., 2., 1., 0., 0.]), np.array([0., 0., 0., 3., 1.]))
    assert overlap == .5
    np.testing.assert_allclose(np.bincount(groups, a), np.bincount(groups, b))
    assert a[2] == 0.


def test_match_uses_full_lot_size_not_split_and_respects_storage_duration():
    r = np.zeros(4, dtype=COLUMNS)
    r["g"] = [0, 0, 9, 0]
    r["lot"] = [10., 10., 1000., 10.]
    r["q"] = [1., 9., 1., 1.]
    r["age"][3] = 2
    assert strata(r)[0] == strata(r)[1] != strata(r)[2]
    assert strata(r, relative=True)[0] == strata(r, relative=True)[2]
    assert strata(r)[0] != strata(r)[3]


def test_effective_need_changes_on_own_turn_not_at_global_barrier():
    r = np.zeros(3, dtype=COLUMNS)
    r["c"] = [0, 1, 2]
    r["g"] = 1
    old = np.array([[1., 1., 2.]])
    updated = np.array([[2., 3., 4.]])
    elastic = np.array([[1., 5.]])
    np.testing.assert_array_equal(delivery_need(r, 1, old, updated, elastic), [9., 14., 9.])


def test_large_difference_is_symmetric_in_barter_goods():
    r = np.zeros(4, dtype=COLUMNS)
    r["paid"] = [0, 3, 0, 29]
    r["obtained"] = [3, 0, 2, 28]
    np.testing.assert_array_equal(outcomes(r)["need_ratio10"], [True, True, False, False])


def test_independent_countergoods_condition_on_intermediary_and_period():
    r = np.zeros(4, dtype=COLUMNS)
    r["cycle"] = [25, 25, 25, 34]
    r["b"] = [1, 1, 2, 1]
    r["q"] = [1, 3, 5, 6]
    r["paid"] = [0, 5, 0, 0]
    r["obtained"] = r["paid"]
    result = independent(r, 8)
    assert not result["far"].any()
    np.testing.assert_allclose(result["expected_far"], [.75, .25, 0., 0.])


def test_history_excludes_intermediary_but_counts_alternate_contact_and_direct_edge():
    r = np.zeros(1, dtype=COLUMNS)
    r["b"], r["c"] = 1, 2
    edges = np.zeros((4, 4), dtype=bool)
    edges[[0, 2], 1] = edges[1, [0, 2]] = True
    assert connections(r, edges)["isolated"][0]
    edges[[0, 2], 3] = edges[3, [0, 2]] = True
    result = connections(r, edges)
    assert not result["isolated"][0]
    assert result["shared"][0] == result["jaccard"][0] == 1.
    edges[0, 2] = edges[2, 0] = True
    assert connections(r, edges)["direct"][0]
