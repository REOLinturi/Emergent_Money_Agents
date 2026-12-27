from copy import deepcopy

import pytest

from scripts import price_search_checks as c


def pair():
    cfg = dict(population=10000, goods=100, acquaintances=100, active_acquaintances=100,
               experimental_personal_prices=True, seed=2039, experimental_surplus_rule="legacy")
    row = dict(arrays=71, metrics=78, counters=9, attempts=8, accepted=5, cycle=251,
               match=True, live=True, prep=[False,0], trace_sha256="b"*64,
               reasons=dict(consumption=dict(accepted=4, need=1), inventory=dict(accepted=1, offer=2)))
    audit = dict(cycles=[row], start=250, config=deepcopy(cfg), path="A", source_sha256="a"*64)
    tests = [dict(order=c.order(i), seconds=dict(buffer=4.4, combo=4., obs=4.01, winner=4.3))
             for i in range(8)]
    timed = dict(step=251, config=cfg, path="A", state_sha256="a"*64, trials=tests,
                 warmup=dict(order=c.order(-1)), equality=dict(control_live=True, live=True, equal=True,
                 arrays=71, counters=9, fields=78, trades=5, prep_overlap=dict(enabled=False)),
                 **c.summarize(tests))
    return timed, audit


def test_only_count_one_decision_check_per_selected_state():
    p = c.join(*pair())
    report = c.aggregate([p])
    assert (report["attempts"], report["accepted"]) == (8, 5)
    assert report["contrasts"]["buffer_to_combo"]["pairs"] == 8
    assert report["contrasts"]["obs_to_combo"]["passed"] == 0
    assert report["contrasts"]["buffer_to_combo"]["passed"] == 1
    with pytest.raises(ValueError):
        c.aggregate([p, p])


@pytest.mark.parametrize("failure", ["slot", "seed", "file", "input", "warm", "step", "field",
                                     "attempt", "decision", "price", "order", "ratio", "trade"])
def test_source_and_decision_consistency(failure):
    p, q = pair()
    row, = q["cycles"]
    if failure == "slot":
        q["config"]["active_acquaintances"] = 24
    if failure == "seed":
        q["config"]["seed"] = 1
    if failure == "file":
        p["path"] = "B"
    if failure == "input":
        q["source_sha256"] = "b"*64
    if failure == "warm":
        p["warmup"]["order"].reverse()
    if failure == "step":
        row["cycle"] += 1
    if failure == "field":
        row["arrays"] -= 1
    if failure == "attempt":
        row["attempts"] += 1
    if failure == "decision":
        row["match"] = False
    if failure == "price":
        q["cold_prices"] = True
    if failure == "order":
        p["trials"][-1]["order"].reverse()
    if failure == "ratio":
        p["contrasts"]["obs_to_combo"]["ratio"] = 42
    if failure == "trade":
        p["equality"]["trades"] -= 1
    with pytest.raises(ValueError):
        c.join(p, q)


def test_recorded_timings_are_matched_to_audited_decisions(monkeypatch, tmp_path):
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    src = root/"experiment_results"
    if (not (src/"price_audit_combo_100_2131.json").is_file()
            or not (src/"price_target_material_500.json").is_file()
            or not (root/"runs/price_target_fast/state_500/checkpoint_latest.npz").is_file()):
        pytest.skip("Optional full-state evidence not present")
    monkeypatch.chdir(root)
    dest = tmp_path/"verified.json"
    monkeypatch.setattr(c, "_atomic_write_json",
                        lambda _, obj: dest.write_text(json.dumps(obj), encoding="utf-8"))
    results = c.run(src)
    assert results == json.loads(dest.read_bytes())
    summary = results["summary"]
    assert summary["steps"] == 6 and summary["attempts"] > summary["accepted"] > 0
    assert summary["contrasts"]["buffer_to_combo"]["pairs"] == 48
