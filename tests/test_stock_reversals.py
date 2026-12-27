from collections import Counter

import numpy as np
import pytest

from scripts.audit_private_gains import margins
from scripts.audit_trade_memory import audit_receipts, check_cycles
from scripts.audit_stock_reversals import outcome, reversals


def trade(receive, pay, peer=1, q=10., rate=1., incoming=.8, outgoing=.9):
    return [receive, peer, pay, 0, 1, 100, q, rate, incoming, outgoing]


def test_changes_only_for_same_peer_until_third_use():
    a = trade(0, 1)
    b = trade(1, 0)
    other = trade(1, 0, peer=2)
    assert list(reversals([a, other, trade(3, 4), b])) == [(0, 3)]
    assert not list(reversals([a, trade(2, 1, peer=2), b]))
    assert not list(reversals([a, trade(0, 2), b]))
    assert not list(reversals([a, a, other]))
    assert list(reversals([a, b, a])) == [(0, 1), (1, 2)]


def test_gain_for_one_side_does_not_imply_a_gain_for_the_other():
    result = outcome(trade(0, 1), trade(1, 0, rate=.5, q=18))
    assert result["actor_recovery"] == pytest.approx(1.62)
    assert result["peer_recovery"] == pytest.approx(.32)
    assert result["actor_delta_xy"] == pytest.approx([0., 18-10/.9])
    assert result["peer_delta_xy"] == pytest.approx([9-10/.8, 10-18/.8])


def test_midpoint_splits_terms_not_subjective_time_and_limits_can_cross():
    # A buys X at a high reservation value, then sells it using a lower one.
    # B consistently values both goods at 1; each leg retains 80 percent.
    first = trade(0, 1, incoming=.8, outgoing=.8, rate=(1/.8 + 2.5*.8)/2)
    second = trade(1, 0, incoming=.8, outgoing=.8, rate=(1/.8 + .9*.8/.5)/2)
    for event, bid, ask in [(first, 2.5, 1.), (second, .9, .5)]:
        m = margins(event, bid, ask, 1., 1.)
        assert m["room_a"] == pytest.approx(m["room_b"])
        assert m["gain_a"] > 0 and m["gain_b"] > 0
        assert m["gain_a"] != pytest.approx(m["gain_b"])
    assert max(outcome(first, second)["actor_delta_xy"]) < 0


def test_unit_recovery_is_not_the_net_result_of_unequal_quantities():
    a, b = trade(0, 1), trade(1, 0, q=1)
    result = outcome(a, b)
    assert result["actor_recovery"] == pytest.approx(.81)
    assert result["peer_recovery"] == pytest.approx(.64)
    assert result["actor_delta_xy"][0] > 0
    assert result["peer_delta_xy"][1] > 0


def test_triangle_loss_is_not_inferred_from_the_route_alone():
    counts = Counter()
    start = [trade(1, 0), trade(2, 1, peer=2)]
    check_cycles(None, 0, start + [trade(0, 2)], counts, {})
    assert counts["triangle_windows"] == counts["triangle_dominated"] == 1
    check_cycles(None, 0, start + [trade(0, 2, q=12)], counts, {})
    assert counts["triangle_windows"] == 2 and counts["triangle_dominated"] == 1
    check_cycles(None, 0, start + [trade(3, 2)], counts, {})
    assert counts["triangle_windows"] == 2


def test_overlapping_triangles_tag_each_trade_only_once():
    actual = [trade(1, 0), trade(2, 1), trade(0, 2), trade(1, 0)]
    counts, indices = Counter(), set()
    check_cycles(None, 0, actual, counts, {}, dominated_indices=indices, rare=[True, False, False])
    assert counts["triangle_dominated"] == counts["dominated_with_1_rare"] == 2
    assert indices == {0, 1, 2, 3}


def test_receipt_audit_distinguishes_third_good_and_new_outflow():
    a = trade(0, 1)
    # B benefits at this rate; only A needs a replacement outflow.
    b = trade(1, 0, rate=2.)
    opening = np.full((4, 3), 100.)
    with pytest.raises(AssertionError):
        audit_receipts(0, [a, trade(2, 0, peer=2), b], opening, .5, "memory", Counter(), {})
    counts = Counter()
    audit_receipts(0, [a, trade(2, 1, peer=2), b], opening, .5, "memory", counts, {})
    assert counts["buybacks"] == 1 and not counts["accepted_despite_v2"]
    audit_receipts(0, [a, trade(0, 1, peer=2), b], opening, .5, "memory", counts, {})
    assert counts["accepted_despite_v2"] == 1
