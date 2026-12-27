from collections import Counter

import numpy as np
import pytest

from scripts.acceptance_choices import compare, FIELDS
from scripts.acceptance_history import AGENTS, GOODS, SIZE, observe, summarize, outcomes
from scripts.acceptance_joint import overlap, LABELS
from scripts.trace_inventory_circulation import TRADE


def test_repeated_trades_and_reverse_legs_are_different_from_active_dates():
    t = np.zeros(3, dtype=TRADE)
    t["actor"], t["peer"] = [0, 0, 2], [1, 1, 0]
    t["x"], t["y"] = [29, 29, 3], [3, 3, 6]
    t["inventory"] = [True, False, False]
    pairs = np.zeros(AGENTS**2, np.int16)
    swaps = np.zeros(SIZE*GOODS, np.int16)
    history = [observe(t[:0], day, pairs, swaps) for day in range(375, 379)]
    entry = observe(t, 379, pairs, swaps)
    history.append(entry)
    assert entry["pair"][0] == 379 and entry["swap"][0] == 379
    s = summarize(history)
    assert s["count"][3] == 3 and s["days"][3] == 1
    assert s["kinds"][3] == 2 and s["breadth"][3] == 2
    assert s["kinds"][GOODS+29] == 1 and s["days"][2*GOODS+6] == 1
    assert s["kinds20"][3] == -1
    two = summarize(history[1:]+[observe(t[:1], 380, pairs, swaps)])
    assert two["days"][3] == 2 and two["kinds"][3] == 2


def test_long_measure_counts_distinct_blocks_not_days():
    past = []
    for day in range(20):
        marks = np.zeros(SIZE, np.uint32)
        if day in (0, 1, 6, 12, 14):
            marks[4] = 2 if day != 14 else 32
        past.append(dict(marks=marks, deals=(marks != 0).astype(int),
                         recipients=np.array([], int)))
    h = summarize(past)
    assert h["blocks"][4] == 3 and h["kinds20"][4] == 2
    assert h["days"][4] == h["kinds"][4] == 0 and h["lag"][4] == 6


def test_new_relationship_is_not_necessarily_a_new_countergood():
    days = {n: dict(used=np.arange(4), pair=np.array([374, 375, 374, 0]),
                    swap=np.array([375, 374, 374, 0]), hours=np.arange(1., 5.),
                    blocked=np.tile([1, 1, 1, 0], (3, 1)).astype(bool))
            for n in range(380, 383)}
    r = outcomes(days, 380)
    np.testing.assert_array_equal(r["both_new_none"][:4], [False, False, True, False])
    np.testing.assert_array_equal(r["stranger_none"][:4], [True, False, True, False])
    assert r["time_new"][2] == 3 and r["time_new"][1] == 0


def test_four_way_match_equalizes_support_and_excludes_incomplete_strata():
    d = dict(hit=np.array([0, 0, 1, 1, 1, 1, 1]))
    complete = np.array([0, 0, 0, 0, 0, 1, 1])
    p = np.array([0, 0, 0, 1, 1, 0, 0], bool)
    v = np.array([0, 1, 1, 0, 1, 0, 1], bool)
    r = overlap(d, complete >= 0, [complete], p, v, ["hit"])
    assert r["weight"] == 1 and r["strata"] == 1
    assert [r[k]["sum"]["hit"] for k in LABELS] == [0, .5, 1, 1]
    assert r["interaction"]["hit"] == -.5
    for m in (complete == 1, complete == 2):
        r = overlap(d, m, [complete], p, v, ["hit"])
        assert r["weight"] == 0 and "interaction" not in r


def test_each_choice_has_one_vote_and_missing_opening_positions_are_excluded():
    t = np.zeros(1, dtype=TRADE)
    t["actor"], t["x"] = 0, 1
    rows = np.ones((5, len(FIELDS)))
    rows[:, FIELDS.index("index")] = 0
    rows[:, FIELDS.index("g")] = np.arange(5)
    rows[3, FIELDS.index("q")] = 0
    d = dict(key=np.arange(4), days=np.full(4, 5), kinds=np.array([5, 6, 7, 8]),
             count=np.full(4, 12), breadth=np.full(4, 7), retention=np.ones(SIZE))
    out = Counter()
    compare(rows, t, d, 0, 4, out)
    assert out["busy_days_kinds_sets"] == 1
    assert out["busy_days_kinds_higher"] == pytest.approx(.5)
    assert out["busy_days_kinds_lower"] == pytest.approx(.5)
