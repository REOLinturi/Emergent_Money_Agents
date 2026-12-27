from collections import Counter
import math

import pytest

from scripts import price_search_workers as w


def repeats():
    return [dict(order=w.order(i),steps={k:dict(wall=v,cpu=v*1.5)
            for k,v in zip(w.NAMES,(10.,9.,8.,7.),strict=True)}) for i in range(w.TRIALS)]


def test_all_positions_and_immediate_predecessors():
    schedule = [w.order(i) for i in range(w.TRIALS)]
    for j in range(4):
        assert Counter(s[j] for s in schedule)=={k:2 for k in w.NAMES}
    pairs = Counter((a,b) for row in schedule for a,b in zip(row,row[1:]))
    assert pairs=={(a,b):2 for a in w.NAMES for b in w.NAMES if a!=b}


def test_cpu_occupancy_separate_from_elapsed_time():
    a = w.stats(repeats())
    assert a["cells"]["buffer1"]["occupation"]==1.5
    assert a["contrasts"]["buffer1_buffer8"]["saved"]==pytest.approx(.2)
    assert a["contrasts"]["buffer8_combo8"]["saved"]==pytest.approx(.125)
    for it in a["contrasts"].values():
        assert it["wins"]==it["pairs"]==8 and it["passed"]


@pytest.mark.parametrize("factor",[1.,1.005,1.02])
def test_small_changes_not_promoted(factor):
    rows = repeats()
    for r in rows:
        r["steps"]["buffer1"]["wall"]=r["steps"]["buffer8"]["wall"]*factor
    assert not w.stats(rows)["contrasts"]["buffer1_buffer8"]["passed"]


def test_order_effect_and_inconsistent_sign():
    rows = repeats()
    for r in rows:
        if r["order"].index("buffer1") > r["order"].index("buffer8"):
            r["steps"]["buffer1"]["wall"]=7.9
    outcome=w.stats(rows)["contrasts"]["buffer1_buffer8"]
    assert outcome["wins"]==4 and not outcome["passed"]


@pytest.mark.parametrize("change",["short","dupe","missing","clock","negative","nan"])
def test_bad_schedule(change):
    rows = repeats()
    if change=="short":
        rows.pop()
    elif change=="dupe":
        rows[0]=rows[1]
    elif change=="missing":
        rows[0]["steps"].pop("combo1")
    elif change=="clock":
        rows[2]["steps"]["combo8"]["extra"]=0
    elif change=="negative":
        rows[1]["steps"]["buffer8"]["cpu"]=-1.
    else:
        rows[1]["steps"]["buffer1"]["wall"]=math.nan
    with pytest.raises(ValueError):
        w.stats(rows)


def test_wrong_count_rejected_before_clone(monkeypatch):
    monkeypatch.setattr(w,"WORK",(1,None,None))
    with pytest.raises(ValueError,match="Wrong worker"):
        w.once("combo8",False,None,None,None)
