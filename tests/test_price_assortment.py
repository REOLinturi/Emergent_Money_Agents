import numpy as np
import pytest

from scripts.run_price_assortment import payment_detail, verify_row
from scripts.trace_inventory_circulation import TRADE


def sample(m, records):
    trades = np.zeros(len(records), TRADE)
    for r, values in zip(trades, records, strict=True):
        for k, v in zip(("actor", "x", "y", "y_gross", "inventory"), values, strict=True):
            r[k] = v
    ask = np.ones((3, m), np.float32)
    ask[0] = 2.
    return trades, ask, np.arange(1, m+1, dtype=np.float32)


def observe(m, records):
    t, ask, need = sample(m, records)
    mask, stats, products = payment_detail(t, ask, need)
    products["pay"] = np.bincount(t["y"][~t["inventory"]], minlength=m)
    verify_row(stats, products, mask)
    return mask, stats, products


def test_high_indices_and_repeated_needs():
    mask, p, a = observe(100, [(0, 0, 24, 2, False), (0, 99, 24, 1, False),
                               (1, 0, 24, 1, False), (1, 0, 24, 2, False),
                               (1, 64, 24, 5, True), (2, 1, 25, 3, False)])
    assert mask.sum() == 25 and mask[24] and not mask[25]
    assert p == dict(consume=5,rare_consume=4,consumption_value=12.,rare_value=9.,
                     used=3,used_rare=2,diverse=1,diverse_rare=1)
    assert a["pay_pairs"][24] == 3 and a["pay_people"][24] == 2
    assert a["pay_diverse"][24] == 1 and a["pay_value"][24] == 9.


def test_distinct_goods_do_not_merge_on_word_boundaries():
    _, p, a = observe(100, [(2,x,99,1.,False) for x in (0,32,64,96,96)])
    assert p["diverse"] == 1 and p["diverse_rare"] == 0
    assert a["pay_pairs"][99] == 4 and a["pay_people"][99] == 1


@pytest.mark.parametrize("m", [30,100])
def test_control_equivalence_and_empty_payment(m):
    mask, p, _ = observe(m, [])
    assert not any(p.values()) and mask.sum() == (m+3)//4
    rng = np.random.default_rng(m)
    records = [(int(rng.integers(3)), *rng.choice(m,2,replace=False), int(rng.integers(1,4)),
                bool(rng.integers(2))) for _ in range(500)]
    mask, p, a = observe(m, records)
    observed = {}
    for who, x, y, _, stocked in records:
        if not stocked:
            observed.setdefault((who, y), set()).add(x)
    assert p["used"] == len(observed)
    assert p["diverse"] == sum(len(v) >= 2 for v in observed.values())
    assert p["diverse_rare"] == sum(len(v)>=2 and mask[y] for (_, y), v in observed.items())
    assert sum(a["pay_pairs"]) == sum(map(len, observed.values()))


def test_rank_by_need_not_identifier():
    t, ask, need = sample(30, [(1, 22, 29, 1., False)])
    mask, p, _ = payment_detail(t, ask, need[::-1])
    assert mask.sum() == 8 and mask[29] and not mask[0] and p["rare_consume"] == 1


def test_reject_misaligned_counts_and_self_payment():
    mask, p, a = observe(30, [(1, 22, 29, 1., False)])
    a["pay_pairs"][29] += 1
    with pytest.raises(ValueError):
        verify_row(p, a, mask)
    with pytest.raises(ValueError):
        observe(30, [(1, 29, 29, 1., False)])
