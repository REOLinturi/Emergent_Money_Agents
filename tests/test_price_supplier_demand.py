import numpy as np
import pytest

from scripts.price_supplier_demand import (
    FIELDS, gates, add_counts, tables, finish, validate, expected_rows, verify_focus,
)


def records(**kw):
    d=dict(a=2,b=0,x=1,phase=2,target=5.,stock=1.,gate=2.,wants=1,out=1,
           pay=1,joint=1,margin=1,upper=3.,spare=2.,feasible=1.5,spare_only=1.,
           existing=0.,blocked=0.,relaxed=1.5,attempts=8,maximum=12)
    d.update(kw)
    return np.array([d[k] for k in FIELDS],float)


def check(xs, peers=None):
    mask=np.array([[False,True],[True,False],[False,False]])
    return validate(xs,mask,mask.astype(float)*3.,mask.astype(float)*2.,peers)


def test_trace_contacts_match_both_sessions_after_turn():
    peers=expected_rows(np.array([[False,True],[True,False],[False,False]]),
                        np.array([[2,-1],[2,-1],[0,-1]]))
    assert peers.tolist()==[2*3*2+1]
    d=check(np.r_[records(),records(phase=1)],peers)
    assert gates(d)["possible"].all()
    with pytest.raises(AssertionError):
        check(records(),peers)


@pytest.mark.parametrize("invalid", [
    {"b":2}, {"x":0}, {"stock":4}, {"spare":4}, {"upper":2}, {"b":-2},
    {"pay":0}, {"margin":0}, {"joint":0}, {"phase":3}, {"wants":0},
    {"spare_only":2.5}, {"existing":1.}, {"blocked":1.}, {"relaxed":1.},
    {"attempts":12}, {"a":1.3}, {"gate":np.inf}, {"out":2},
])
def test_bad_proofs_cannot_be_credited_as_sales(invalid):
    with pytest.raises(ValueError):
        check(records(**invalid))


def test_unblocked_and_disallowed_are_not_shelf_effects():
    v=check(records(out=0,stock=4.,feasible=0.,spare_only=0.,relaxed=0.,existing=1.,blocked=2.))
    gate=gates(v)
    assert gate["stocked"][0] and gate["existing"][0] and gate["blocked"][0]
    assert not gate["possible"][0]
    v=check(records(feasible=0.,spare_only=0.))
    assert gates(v)["relaxed"][0] and not gates(v)["possible"][0]


def test_two_witnesses_are_only_one_supported_producer_turn():
    v=check(np.r_[records(),records(a=1)])
    with pytest.raises(ValueError):
        check(np.r_[records(),records()])
    leaders={"earlier":np.array([1,0])}
    table=tables(leaders,2)
    examples={}
    add_counts(table,v,leaders,2,7,examples)
    assert len(examples)==2
    d=finish(table,[dict(earlier=np.ones((2,2),int))],leaders)
    rec=d["earlier"][1]["consumption"]
    assert rec["possible"]==2
    assert rec["possible_turns"]==1
    assert rec["conservative_turns"]==1
    with pytest.raises(ValueError):
        finish(table,[dict(earlier=np.zeros((2,2),int))],leaders)


def test_cannot_compare_different_decision_hashes():
    prior=dict.fromkeys(("checkpoint","first","start","cycle","population","folder","verified","trades",
                         "decisions","goods","contacts"),123)
    prior["results"]={"earlier":[dict(first_agent=1,good=0)]}
    proof={**prior,"results":{"earlier":[dict(agent=1,good=0)]}}
    verify_focus(proof,prior)
    with pytest.raises(ValueError):
        verify_focus({**proof,"decisions":0},prior)
    with pytest.raises(ValueError):
        verify_focus({**proof,"results":{"earlier":[dict(agent=0,good=0)]}},prior)


def test_original_build_signs_only_verified_steps(monkeypatch, tmp_path):
    import hashlib
    from scripts import price_supplier_demand as s

    binary = tmp_path / "source"
    binary.write_bytes(b"old")
    monkeypatch.setattr(s, "native_binary_path", lambda: binary)
    metrics = {"x": 1.5}
    decisions = {f"{k}_{n}": n for k in ("attempts", "settlements", "published") for n in range(4)}
    step = hashlib.sha256(s.signature(metrics, decisions)).hexdigest()
    prior = dict(native=s.digest(binary), folder=str(tmp_path), start=5, cycle=6, decisions=step)
    monkeypatch.setattr(s, "history", lambda *args: {6: (metrics, {**decisions, "unrelated": 7})})
    ref = dict(s.reference(prior), focus="record")
    assert ref["steps"] == [step]
    s.verify_reference(ref, prior, "record")
    for bad in (dict(first=1), dict(native="new"), dict(steps=[]), dict(focus="other")):
        with pytest.raises(ValueError):
            s.verify_reference({**ref, **bad}, prior, "record")
    decisions["attempts_0"] += 1
    with pytest.raises(ValueError, match="trajectory"):
        s.reference(prior)
    binary.write_bytes(b"new")
    with pytest.raises(ValueError, match="original"):
        s.reference(prior)
