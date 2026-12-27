from collections import Counter
from itertools import combinations

import pytest

from scripts import price_worker_cycles as w


def panel():
    rows = []
    for t in range(w.FIRST,w.LAST+1):
        times = {}
        for k in w.NAMES:
            step = 2. if k.startswith("buffer") else 1.
            report = .5 if k.endswith("1") else .25
            write = 1. if t%5==0 else 0.
            times[k] = dict(step=step,report=report,write=write,total=step+report+write)
        rows.append(dict(cycle=t,order=w.sequence(t),saved=t%5==0,attempts=21,accepted=14,times=times))
    return rows


@pytest.mark.parametrize("saved", [True,False])
def test_balanced_pairs_and_positions(saved):
    rows = [r["order"] for r in panel() if r["saved"]==saved]
    for a,b in combinations(w.NAMES,2):
        assert 2*sum(x.index(a)<x.index(b) for x in rows)==len(rows)
    for k in w.NAMES:
        counts = Counter(x.index(k) for x in rows)
        assert len(counts)==4
        assert max(counts.values())-min(counts.values())<=1


def test_separate_step_and_report():
    result = w.summary(panel())
    assert result["writes"]["write"]["n"]==10
    assert "write" not in result["normal"]
    assert result["all"]["total"]["mean"]["combo1"]==1.7
    assert result["all"]["total"]["contrasts"]["combo1_combo8"]["ratio"]==pytest.approx(1.7/1.45)
    assert result["all"]["report"]["contrasts"]["buffer1_buffer8"]["passed"]
    assert not result["all"]["step"]["contrasts"]["buffer1_buffer8"]["passed"]
    assert result["all"]["step"]["contrasts"]["buffer1_combo1"]["wins"]==50


@pytest.mark.parametrize("case", ["missing","order","timing","zero","phase","write","extra","count","day"])
def test_invalid_measurement(case):
    rows = panel()
    day = rows[4]
    timer = day["times"]["combo1"]
    if case=="missing":
        rows.pop()
    elif case=="order":
        day["order"].reverse()
    elif case=="timing":
        timer["step"] = float("nan")
    elif case=="zero":
        timer.update(write=0., total=1.5)
    elif case=="phase":
        day["saved"] = False
    elif case=="write":
        del timer["write"]
    elif case=="extra":
        timer["total"] += .001
    elif case=="count":
        day["accepted"] = 99
    elif case=="day":
        day["cycle"] += 1
    with pytest.raises(ValueError):
        w.summary(rows)
