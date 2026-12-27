from dataclasses import dataclass

import numpy as np
import pytest

from scripts import price_search_continuity as c


def pair(i, clock=True):
    saved = i % 5 == 0 and clock
    data = dict(cycle=i, first=c.NAMES[(i-c.FIRST)%2], attempts=9, accepted=4, saved=saved)
    if not clock:
        return dict(**data,trace="a"*64,decisions={str(j):0 for j in range(12)})
    pairing = {}
    for key, t in zip(c.NAMES,(5.,4.)):
        w = float(saved)
        pairing[key] = dict(step=t,report=.5,write=w,total=t+.5+w)
    return dict(**data,times=pairing)


def record(clock=True):
    return [pair(i,clock) for i in range(c.FIRST,c.LAST+1)]


def test_paired_aggregate_preserves_schedule_and_both_orders():
    r = c.totals(record(),True)
    assert r["steps"] == 50 and r["attempts"] == 450 and r["accepted"] == 200
    assert (r["saved"]["n"],r["usual"]["n"]) == (10,40)
    assert r["all"]["ratio_total"] == pytest.approx((5.5*50+10)/(4.5*50+10))
    assert r["saved"]["ratio"] == pytest.approx(6.5/5.5)
    assert r["all"]["speed_step"] == pytest.approx(1.25)
    assert r["all"]["wins"] == 50 and r["all"]["passed"]


def test_imbalance_cannot_win_with_a_faster_sum_alone():
    data = record()
    for r in data[::2]:
        r["times"]["combo"]["step"] += 1.05
        r["times"]["combo"]["total"] += 1.05
    p = c.totals(data,True)["all"]
    assert p["ratio_total"] > 1. and not p["passed"]


@pytest.mark.parametrize("kind",["clock","nan","order","saved","attempt","mix","gap"])
def test_invalid_chronology_fails(kind):
    q = record()
    if kind == "clock":
        q[5]["times"]["combo"]["total"] -= 1.
    if kind == "nan":
        q[27]["times"]["buffer"]["report"] = np.nan
    if kind == "order":
        q[3]["first"] = q[2]["first"]
    if kind == "saved":
        q[4]["saved"] = False
    if kind == "attempt":
        q[4]["attempts"] = 0
    if kind == "mix":
        q[0] = pair(451,False)
    if kind == "gap":
        q.pop()
    with pytest.raises(ValueError):
        c.totals(q,True)


def test_trace_cannot_be_reused_with_mismatched_metadata_or_changed_totals():
    r = record(False)
    data = dict(rows=r, totals=c.totals(r,False), end_matches=True, metrics=78,
                state_arrays=71, counters=9, restarts=[475], criteria={"key":"good"})
    c.validate(data,{"key":"good"},False)
    with pytest.raises(ValueError):
        c.validate(data,{"key":"wrong"},False)
    with pytest.raises(ValueError):
        c.validate({**data,"restarts":[]},{"key":"good"},False)
    r[1]["attempts"] += 1
    with pytest.raises(ValueError):
        c.validate(data,{"key":"good"},False)


@dataclass
class State:
    quantity: np.ndarray
    price: float = 1.


@dataclass
class Model:
    stock: State
    owner: int = 0


def test_state_order_type_signed_zero_and_scalar_guards():
    a = Model(State(np.array([2.,0.])))
    assert c.arrays_equal(a,a) == 1
    with pytest.raises(ValueError):
        c.arrays_equal(a,Model(State(np.array([2.,-0.]))))
    with pytest.raises(ValueError):
        c.arrays_equal(a,Model(State(np.array([2.,0.],np.float32))))
    with pytest.raises(ValueError):
        c.arrays_equal(a,Model(State(a.stock.quantity,4.)))
    with pytest.raises(ValueError):
        c.arrays_equal(a,Model(State(a.stock.quantity[::-1])))
    with pytest.raises(ValueError):
        c.arrays_equal(a,Model(a.stock,2))


def test_audit_and_timed_steps_are_not_mixed():
    r = record(False)
    assert "all" not in c.totals(r,False)
    r[-1]["times"] = {}
    with pytest.raises(ValueError):
        c.totals(r,False)
