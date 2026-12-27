from copy import deepcopy

import pytest

from scripts.price_assortment_chronology import append_panels, check_trace, corroborate
from scripts.price_pause_routes import supplement


@pytest.fixture
def record():
    return dict(inputs=dict(dimensions=[10000, 30, 100], source="runs/s",
                            history="hash", native="native", replay="forward-v1"),
                routes=dict(end_state="matched", matched_cycles=200, output=[40]),
                joint=[{} for _ in range(30)])


def test_pair_requires_same_population_active_market_and_observation_protocol(record):
    stats = dict(source="runs/s", meta="hash")
    check_trace(record, stats, "native", 30)
    for k, other in [("native", "other"), ("source", "elsewhere"), ("replay", None),
                     ("dimensions", [10000, 30, 24]), ("history", "other")]:
        side = deepcopy(record)
        side["inputs"][k] = other
        with pytest.raises(ValueError):
            check_trace(side, stats, "native", 30)


def test_100_good_sample_needs_all_cycles(record):
    record["inputs"]["dimensions"][1] = 100
    del record["inputs"]["replay"]
    stats = dict(source="runs/s", meta="hash")
    check_trace(record, stats, "native", 100)
    record["routes"]["matched_cycles"] = 199
    with pytest.raises(ValueError):
        check_trace(record, stats, "native", 100)


@pytest.mark.parametrize("key, value", [("settled", 7), ("proposed", 11), ("trace", "other")])
def test_equal_macros_not_a_substitute_for_same_attempts(record, key, value):
    before = dict(settled=6, proposed=10, trace="original")
    with pytest.raises(ValueError, match="history"):
        corroborate(record, record, {**before, key: value}, before, None)


def test_wide_results_must_be_identical_including_suppliers(record):
    before = dict(settled=6, proposed=10, trace="original", suppliers=[2])
    corroborate(record, record, before.copy(), before, None)
    with pytest.raises(ValueError, match="100-good"):
        corroborate(record, record, {**before, "suppliers": [1]}, before, None)
    prior = deepcopy(record)
    prior["routes"]["output"] = [37]
    with pytest.raises(ValueError, match="Production"):
        corroborate(record, prior, before, before, None)


def test_no_cross_catalogue_or_friend_count_replacement(record, tmp_path):
    record["inputs"]["dimensions"][1] = 100
    with pytest.raises(ValueError, match="catalogue"):
        supplement(record, tmp_path)
    record["inputs"]["dimensions"] = [10000, 30, 30]
    with pytest.raises(ValueError, match="catchment"):
        supplement(record, tmp_path)


def test_access_and_jobs_are_not_weighted_twice():
    bins = {key: [] for key in ("panels", "groups", "careers", "delivery")}
    contacts = dict(opportunity=.2, forward_available=.1, forward_three=.12)
    sample = dict(contacts=contacts)
    for label, amount in (("equal", 1.), ("units", .8)):
        role = dict(group="rare", position="origin", weight=label, again=amount)
        sample[label] = dict(tce=dict(tce_one=amount), roles={"origin": role},
                             depth={"collector": dict(share=amount)})
    traces = dict(books=dict(fifo=dict(careers=[], groups={"rare": sample})))
    append_panels(traces, bins, 2129, "buffer-hold", 30)
    assert [r["again"] for r in bins["groups"]] == [.8, 1.]
    for r in bins["delivery"]:
        assert (r["forward_given"], r["forward_outside"]) == pytest.approx((.5, .025))
        assert r["goods"] == 30
    assert len(bins["panels"]) == 2


def test_two_books_keep_the_same_number_of_friends(monkeypatch, record, tmp_path):
    import scripts.price_pause_routes as fn

    record["channels"] = {book: [{} for _ in range(30)] for book in fn.BOOKS}
    for book in fn.BOOKS:
        record["routes"][book] = dict(career={})
    seen = []
    def contact_rows(rows, n, k):
        seen.append((n, k, len(rows)))
        return [dict(good=g, opportunity=.7) for g in range(len(rows))]

    monkeypatch.setattr(fn, "process", lambda *_: ([], {}))
    monkeypatch.setattr(fn, "balances", lambda *_: {})
    monkeypatch.setattr(fn, "earlier_producers", lambda *_: [])
    monkeypatch.setattr(fn, "flows", lambda *_: [])
    monkeypatch.setattr(fn, "later_rank", lambda *_: [])
    monkeypatch.setattr(fn, "ROLES", ())
    monkeypatch.setattr(fn, "stages", lambda *_: {})
    monkeypatch.setattr(fn, "with_origins", contact_rows)
    sides = supplement(record, tmp_path)["books"]
    assert seen == [(10_000, 100, 30)] * 2
    assert sides["fifo"]["groups"] == sides["lifo"]["groups"]
