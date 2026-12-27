"""Incomplete or ambiguous local traces never enter a finished-diagnostic summary."""

import hashlib
import json

import pytest

from scripts import gpu_exchange as g
from scripts.gpu_turn_summary import summarize


def rows():
    return [
        dict(kind="diagnostic", schema=3, population=20000, threshold=500, kernel=g.KERNEL,
             observer=g.OBSERVER, code="a"*64, first=501, target=502, days=2,
             predecessor="b"*64, seed=2163),
        dict(kind="turn", cycle=501, attempts=711, accepted=707, codes=[707, 1, 0, 3, 0, 0, 0, 0],
             stage=1, actor=32, hit_limit=False, wallet_verified=True, owner_negative=0,
             peer_negative=0, stale=0, refusals=4, bridges=dict(count=20, price_overlap=18,
             prior_same=2, prior_other=18, prior_other_capacity=17, prior_other_capacity_overlap=15)),
        dict(kind="day", cycle=501, peak=711, checked=1, over_threshold=1, accepted=4000),
        dict(kind="day", cycle=502, peak=454, checked=1, over_threshold=0, accepted=4001),
        dict(kind="done", through=502, checked=1),
    ]


def write(folder, data):
    path = folder / "turns.jsonl"
    path.write_bytes(b"".join((json.dumps(x)+"\n").encode() for x in data))
    return path


def test_summary_does_not_expose_private_fields(tmp_path):
    data = rows()
    data[1]["private"] = "ignored"
    path = write(tmp_path, data)
    got = summarize(path)
    assert got["source"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert got["bins"]["inventory_500"] == got["selected"]
    assert got["selected"]["accepted"] == 707 and got["all_accepted"] == 8001
    assert got["peak"] == dict(cycle=501, attempts=711)
    assert got["selected"]["capacity_and_overlap"] == 15
    assert not any(key in json.dumps(got) for key in ("actor", "private", "ignored"))


@pytest.mark.parametrize("index, key, wrong", [
    (0, "observer", "a"*64), (0, "first", 500), (0, "predecessor", None), (0, "seed", True),
    (1, "hit_limit", True), (1, "wallet_verified", False), (1, "refusals", 5),
    (2, "checked", 0), (2, "accepted", 500), (2, "peak", 710), (3, "peak", 500),
    (3, "cycle", 501), (4, "through", 501), (4, "checked", 2),
])
def test_bad_entry(tmp_path, index, key, wrong):
    data = rows()
    data[index][key] = wrong
    with pytest.raises(ValueError):
        summarize(write(tmp_path, data))


def test_missing_or_repeated_entry(tmp_path):
    data = rows()
    for changed in (data[:-1], data[:1]+data[2:], data[:1]+data[1:2]+data[1:], data+data[-1:]):
        with pytest.raises(ValueError):
            summarize(write(tmp_path, changed))
    data[1]["bridges"]["prior_other_capacity_overlap"] = 14
    with pytest.raises(ValueError):
        summarize(write(tmp_path, data))
