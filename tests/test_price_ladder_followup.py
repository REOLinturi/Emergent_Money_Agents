import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.acceptance_history import digest
from scripts.price_ladder import rungs
from scripts.price_ladder_followup import FIELDS, check_actual, follow, read_records


def example():
    row = rungs()[64]
    frames = np.array([[10, 10, row, 12], [11, 11, row, 12], [12, 12, row, 11],
                       [12, 12, row, 12], [12, 12, row, 12], [12, 12, row, 12],
                       [12, 12, row, 12], [15, 15, row, 15]], dtype=np.float32)
    new = frames[1:]
    paid = np.ones_like(new, dtype=bool)
    capped = np.zeros_like(paid)
    capped[0, 0] = True
    capped[1, 1] = True
    allowed = ~capped
    allowed[2, 3] = False
    saved = {k:new.astype(float) for k in FIELDS}
    return saved, dict(covered=paid, level=frames[:-1], next_level=new, replacement=new.astype(float),
                       blocked=capped, step_50_margin_50=allowed)


def test_later_miss_of_new_aspiration_does_not_imply_loss_of_prior_living_standard():
    t, d = example()
    t["living"][1:3, 0] = 11.
    f = follow(t, d)
    assert f["eligible_days"] == 3
    assert f["promotions"]["first"]["ceiling"]["later_miss"] == 1.
    assert f["promotions"]["first"]["ceiling"]["sustained"] == 1.
    assert f["promotions"]["first"]["ceiling"]["first_miss"] == 0.
    assert f["promotions"]["all"]["permitted"]["turns"] == 2
    assert f["promotions"]["all"]["denied"]["turns"] == 3
    assert f["promotions"]["first"]["denied"]["turns"] == 2
    assert f["promotions"]["first"]["headroom"]["turns"] == 1
    assert f["promotions"]["first"]["all"]["turns"] == 3
    # The last day's promotions do not have four future observations.
    assert f["promotions"]["all"]["all"]["turns"] == 5


def test_return_to_same_end_level_does_not_count_as_stationary():
    t, d = example()
    t["living"][3, 2] = 7.
    for arr in [*t.values(), *d.values()]:
        arr[-1] = arr[-2]
    f = follow(t, d)
    assert f["cohorts"]["constant64"]["people"] == 1
    assert f["cohorts"]["constant64"]["any_deep"] == 1.
    assert f["cohorts"]["constant_other"] is None
    assert f["cohorts"]["returned"]["people"] == 1
    assert f["cohorts"]["moved"]["people"] == 3
    assert f["cohorts"]["all"]["people"] == 4


def test_temporary_slump_differs_from_terminal_level():
    t, d = example()
    t["living"][1, 1] = 8.
    sample = follow(t, d)["promotions"]["first"]["permitted"]
    assert sample["people"] == 1
    assert sample["sustained"] == 0.
    assert sample["any_deep"] == 1.
    assert sample["retained"] == 1.


def test_decrease_may_satisfy_current_aspiration_but_not_earlier_one():
    t, d = example()
    for a in t.values():
        a[4:, 3] = 9.
    d["next_level"][4:, 3] = 9.
    sample = follow(t, d)["promotions"]["first"]["headroom"]
    assert sample["any_miss"] == 0.
    assert sample["cut"] == 1.
    assert sample["retained"] == 0.


def test_no_increases_or_empty_group_have_no_estimate():
    t, d = example()
    for a in [*t.values(), *d.values()]:
        a[:, :] = a[:, 2:3]
    assert follow(t, d)["promotions"]["all"]["all"] is None


@pytest.mark.parametrize("kind", ["nonfinite", "overfull", "wrong_day", "missing", "unfunded", "ceiling"])
def test_unverified_person_days_fail_closed(kind):
    t, d = example()
    if kind == "nonfinite":
        t["income"][0, 3] = np.nan
    if kind == "overfull":
        t["living"][0, 3] += 5.
    if kind == "wrong_day":
        d["level"] = d["level"].copy()
        d["level"][3] += 1
    if kind == "missing":
        t.pop("production")
    if kind == "unfunded":
        d["covered"][0, 0] = False
    if kind == "ceiling":
        d["step_50_margin_50"][0, 0] = True
    with pytest.raises(ValueError):
        follow(t, d)


def test_signed_blocks_and_daily_cross_check(tmp_path, monkeypatch):
    x = np.arange(10000, dtype=float)[None, :]
    recipe = {"blocks":{}}
    for day in (8, 9):
        name = tmp_path/f"block_{day}.npz"
        np.savez(name, **{k:x+day for k in FIELDS})
        recipe["blocks"][str(day)] = {name.name:digest(name)}
    (tmp_path/"complete.json").write_text(json.dumps(recipe))
    actual = read_records(tmp_path, 8, 9)
    monkeypatch.setattr("scripts.price_ladder_followup.account",
                        lambda *args: ({k:x[0]+9 for k in FIELDS}, None))
    model = SimpleNamespace(config=None, state=None, cycle=9)
    check_actual(model, None, None, actual, 1)
    actual["assets"][1, 9] = np.nextafter(actual["assets"][1, 9], 0.)
    with pytest.raises(AssertionError):
        check_actual(model, None, None, actual, 1)
    with pytest.raises(ValueError):
        read_records(tmp_path, 8, 10)
    name.write_bytes(b"edited")
    with pytest.raises(ValueError):
        read_records(tmp_path, 8, 9)
