"""Synthetic owner turns; no CUDA import, credentials or hardware."""

import numpy as np
import pytest

from scripts.gpu_long_turn import CAP, G, inspect_turn, patterns, same_peer_bridges


def turn(stage=1):
    actor = 24
    opening = np.full(G, 10.0)
    closing = opening.copy()
    # Peer sells x=1 at 2; owner pays with y=2 at 1. Both gain at rate 3.
    info = np.ones(9*G + G*(1+8*G), dtype=np.float32)
    info[G+1] = 4
    info[9*G] = 25
    info[9*G+1+2*G+1] = 2
    rows = np.array([[actor, 2-stage, 25, 1, 0, 2, code, 1, 4, 2, 3, 1, 1]
                     for code in (7, 0, 2)], dtype=float)
    closing[1] += 2*stage
    closing[2] -= 6
    return dict(rows=rows, status=[3, 1, 1], actor=actor, stage=stage, opening=opening,
                closing=closing, info=info)


@pytest.mark.parametrize("stage", [0, 1])
def test_consumption_is_not_new_inventory(stage):
    d = turn(stage)
    before = d["opening"].copy()
    got = inspect_turn(**d)
    np.testing.assert_array_equal(d["opening"], before)
    assert got["wallet_verified"] and not got["hit_limit"]
    assert got["refusals"] == got["accepted"] == got["stale"] == 1
    assert got["owner_gain"] == got["peer_gain"] == 2


def test_two_friction_legs_and_nonunit_rate():
    d = turn()
    rows = d["rows"]
    # Effective peer ask = 2 / .5, owner's effective bid = 8 * .75.
    d["info"][G+1] = 8
    d["info"][9*G+1+5*G+1] = .5
    d["info"][9*G+1+6*G+2] = .75
    rows[1, 9:] = (1, 5, .5, .75)
    d["closing"][1] = 11
    d["closing"][2] = 10-5/.75
    got = inspect_turn(**d)
    assert got["owner_gain"] == pytest.approx(8-5/.75)
    assert got["peer_gain"] == 1


@pytest.mark.parametrize("key,index,value", [
    ("rows", (1, 0), 26), ("rows", (1, 1), 2), ("rows", (1, 2), 34),
    ("rows", (1, 4), -1), ("rows", (1, 4), .5), ("rows", (2, 6), 7),
    ("rows", (1, 6), 6), ("rows", (1, 10), 3.1), ("rows", (1, 11), .75),
    ("rows", (1, 9), float("nan")), ("closing", 1, 11.999999999),
    ("closing", 2, -1), ("status", 0, -1), ("status", 0, -3), ("status", 1, 2),
])
def test_inconsistent_trace_is_rejected(key, index, value):
    d = turn()
    d[key][index] = value
    with pytest.raises(ValueError):
        inspect_turn(**d)


def test_failed_cap_is_not_reported_as_a_success():
    d = turn()
    d["rows"] = np.repeat(d["rows"][2:], CAP, axis=0)
    d["closing"] = d["opening"].copy()
    d["status"] = [-1, 0, 0]
    got = inspect_turn(**d)
    assert got["hit_limit"] and got["refusals"] == CAP
    assert got["tail"] == {"fills": 0}
    d["status"][0] = CAP
    assert not inspect_turn(**d)["hit_limit"]


def edges(items):
    data = np.zeros((len(items), 13))
    data[:, [2, 3, 5]] = items
    return patterns(data)


def test_reversal_same_and_different_peer():
    a, b = (55, 1, 2), (55, 2, 1)
    got = edges([a, b]*10)
    assert got["reversal_same"] == 19 and got["reversal_other"] == 0
    assert got["suffix_period"] == 2 and got["suffix_length"] == 20
    got = edges([a, (56, 2, 1)]*10)
    assert got["reversal_same"] == 0 and got["reversal_other"] == 19


def test_triangle_not_a_reversal_or_same_edge_repetition():
    got = edges([(28, 4, 9)]+[(30, 2, 1), (12, 3, 2), (18, 1, 3)]*50)
    assert got["reversal_same"] == got["reversal_other"] == 0
    assert got["spend_previous"] == 149
    assert got["suffix_period"] == 3 and got["suffix_length"] == 150
    assert got["consecutive_same_edge"] == 0
    got = edges([(101, 2, 1)]*21)
    assert got["suffix_period"] == 1 and got["consecutive_same_edge"] == 20


def test_no_suffix_from_two_matching_endings():
    got = edges([(33, 2, 1), (34, 1, 2)]*2)
    assert got["suffix_period"] == got["suffix_length"] == 0


def test_bridge_price_is_not_a_guarantee_of_available_stock():
    a = np.zeros((2, 13))
    a[:, 2:6] = [[60, 1, 2, 0], [60, 3, 2, 1]]
    a[:, 9:13] = [[15, 2, .5, 1], [6, 2, 1, .75]]
    own = np.ones((9, G))
    contacts = np.ones((G, 8, G))
    got = same_peer_bridges(a, own, contacts)
    assert got["count"] == 1 and got["price_overlap"] == 0
    own[1, 3] = 2.
    got = same_peer_bridges(a, own, contacts)
    assert got["price_overlap"] == 1
    item = got["leading"][0]
    assert item["good"] == 1 and item["fee"] == 19
    assert item["fee_fraction"] == pytest.approx(19/46)
    a[1, 2] += 1
    assert not same_peer_bridges(a, own, contacts)["count"]
    a[1, 2] -= 1
    a[1, 3] = 0
    assert not same_peer_bridges(a, own, contacts)["count"]
