from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import price_search_factorial as f


def fixture():
    return [dict(order=f.order(i), seconds=dict(buffer=10., obs=8., winner=9., combo=7.95))
            for i in range(8)]


def test_all_positions_and_within_block_neighbours_are_balanced():
    orders = [f.order(i) for i in range(4)]
    for position in zip(*orders):
        assert Counter(position) == Counter(f.NAMES)
    assert Counter((a, b) for r in orders for a, b in zip(r, r[1:])) == Counter(
        itertools.permutations(f.NAMES, 2))


def test_joint_improvement_need_not_be_incremental():
    s = f.summarize(fixture())
    contrast = s["contrasts"]
    assert s["medians"]["winner"] == 9
    assert contrast["buffer_to_obs"]["ratio"] == 1.25
    assert contrast["buffer_to_combo"]["screen"]
    assert contrast["winner_to_combo"]["screen"]
    assert not contrast["obs_to_combo"]["screen"]


def test_improvement_only_when_executed_first_fails():
    rows = fixture()
    for r in rows:
        if r["order"].index("winner") > r["order"].index("buffer"):
            r["seconds"]["winner"] = 10.1
    entry = f.summarize(rows)["contrasts"]["buffer_to_winner"]
    assert entry["wins"] == 4 and not entry["screen"]


@pytest.mark.parametrize("kind", ["shuffle", "missing", "zero", "nan", "partial", "none"])
def test_invalid_times(kind):
    rows = fixture()
    if kind == "shuffle":
        rows.reverse()
    elif kind == "missing":
        rows[0]["seconds"].pop("obs")
    elif kind == "partial":
        rows.pop()
    elif kind == "none":
        rows.clear()
    else:
        rows[1]["seconds"]["combo"] = 0 if kind == "zero" else float("nan")
    with pytest.raises(ValueError):
        f.summarize(rows)


def test_fingerprint_covers_bits_type_shape_and_name(monkeypatch):
    example = np.array([0., 1.])
    monkeypatch.setattr(f, "array_fields", lambda state: state.items())
    items = [dict(x=example), dict(x=example.reshape(1,2)), dict(x=example.view("uint64")),
             dict(x=np.array([-0., 1.])), dict(y=example), dict(x=example,z=example[:0])]
    assert len({f.fingerprint(a) for a in items}) == len(items)
    assert f.fingerprint(items[-1]) == f.fingerprint(dict(reversed(list(items[-1].items()))))


def test_public_comparison_uses_test_keys_not_json_order():
    repo = Path(__file__).resolve().parents[1]
    screen = repo / "experiment_results/price_search_screen.json"
    if not screen.is_file():
        pytest.skip("Optional timing archive not present")
    doc = (repo / "PRICE_SEARCH_PERFORMANCE.md").read_text(encoding="utf-8").splitlines()
    labels = {
        "bycontact": "Pisteytys kaveri kerrallaan",
        "combo": "Voittaja ja hyväksyntähistoria yhdessä",
        "gating": "Osamaksun jälkeinen mitätöinti vasta sulkeutuessa",
        "hint2": "Vastalinkin hakuvihje",
        "obs": "Oma hyväksyntähistoria kaverijärjestyksessä",
        "par": "Ensimmäiset hinnat kahdeksalle säikeelle",
        "scratch24": "Tarjousmuistin uudelleenkäyttö",
        "solo": "Yksi ehdokas ilman erillistä vektoria",
        "winner": "Uudesta tarjouksesta vain parempi päivittää voittajaa",
    }
    series = json.loads(screen.read_bytes())["tests"]
    assert set(labels) == set(series)
    for key, name in labels.items():
        ratios = [series[key]["panels"][str(step)]["ratio"] for step in (16, 51, 251, 491)]
        cols = " | ".join(f"{r:.3f}".replace(".", ",") for r in ratios)
        link = f"scripts/price_search_variants/{key}.patch"
        assert (repo / link).is_file()
        assert doc.count(f"| [{name}]({link}) | {cols} |") == 1
