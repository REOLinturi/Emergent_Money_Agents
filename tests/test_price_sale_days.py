import numpy as np
import pytest

from scripts.price_chain_events import DETAIL, LONG, UNKNOWN, RETURN
from scripts.price_sale_days import (compare, jobs, movements, goods_by_period,
                                    summarize, observe, FIRST, MID)


def sample(day=451, use=452, length=4, qty=4., peer=6):
    s = np.zeros(1, dtype=DETAIL)
    s["birth"] = day
    s["tick"] = use
    s["length"] = length
    s["route"][0, :length] = [2, 4, peer, 8, 9][:length]
    s["qty"] = qty
    base = max(0, day-FIRST)*4
    s["first"] = base + 1
    s["second"] = base + 2
    s["penultimate"] = base + length - 2
    s["latest"] = base + length - 1
    return s


ENDS = np.arange(1, 51)*4


def run(rows, pair=False, unit=4):
    a, b = goods_by_period(rows)
    early = summarize(movements(a, 10, ENDS), 10, unit, pair, FIRST)
    late = summarize(movements(b, 10, ENDS), 10, unit, pair, MID+1)
    return compare(early, late, unit)


def test_one_batch_consumed_on_three_days_is_one_day():
    rows = np.concatenate([sample(451, 451+i) for i in range(3)] + [sample(476, 477)])
    panel = run(rows)
    assert panel["any"] == panel["prior_material_1"] == 4.
    assert panel["prior_days_3"] == 0.
    assert panel["qty_ten"] == 0.


def test_distinct_sales_on_same_day_still_count_once_and_quantities_add():
    rows = np.concatenate([sample(451, 451, qty=2.), sample(451, 452, qty=2.),
                           sample(453, 454), sample(476, 477)])
    rows["second"][1] = 3
    r = run(rows, pair=True)
    assert r["any"] == r["prior_material_1"] == 4.
    assert r["prior_days_3"] == 0.
    rows = rows[[0, 1, 3]]
    assert run(rows, pair=True)["prior_material_1"] == 4.


def test_read_only_prior_cannot_see_the_number_of_future_deliveries():
    first = [sample(day, day) for day in (451, 455, 474)]
    p = run(np.concatenate(first + [sample(476, 477, qty=12.)]), pair=True)
    q = run(np.concatenate(first + [sample(day, day) for day in (476, 477, 500)]), pair=True)
    assert p["prior_material_3"] == q["prior_material_3"] == 12.
    assert p["both_material_3"] == 0.
    assert q["both_material_3"] == 12.
    assert q["count_material_3"] == 1 and q["count_material_5"] == 0


def test_new_buyer_can_have_same_supplier_not_same_link():
    rows = np.concatenate([sample(day, day) for day in range(451, 456)] +
                          [sample(day, day, peer=5) for day in range(476, 481)])
    assert run(rows)["both_material_5"] == 20.
    assert run(rows, pair=True)["any"] == 0.


def test_both_intermediaries_dated_by_own_transfer_not_consumption():
    row = sample(451, 467, 5)
    row["latest"] = 13
    rec = jobs(row, 10, ENDS)
    assert tuple(a.item() for a in rec["onward"]) == (4, 6, 451, 4.)
    assert tuple(a.item() for a in rec["last_relay"]) == (8, 9, 454, 4.)


@pytest.mark.parametrize("sale", [0, 4, 13, 201])
def test_bad_delivery_dates_rejected(sale):
    row = sample(452, 453)
    row["second"] = sale
    with pytest.raises(ValueError):
        movements(row, 10, ENDS)


def test_ignore_prior_vintages_censor_crossovers_and_unresolved_returns():
    rows = np.concatenate([sample(450, 451), sample(475, 476),
                           *[sample(475, 475) for _ in range(3)], sample(476, 477)])
    rows["flags"][2:5] = [RETURN, LONG, UNKNOWN]
    r = run(rows)
    assert r["earlier"] == 0 and r["any"] == 0 and r["total"] == 4.


def test_tiny_early_amount_not_sufficient_for_substantial_days():
    rows = np.concatenate([sample(day, day, qty=1.e-30) for day in range(451, 455)] +
                          [sample(day, day) for day in range(476, 480)])
    r = run(rows)
    assert r["both_days_3"] == 16.
    assert r["qty_tenth"] == r["prior_material_1"] == 0.


def test_mixed_flows_agree_with_prior_control_and_detect_mismatch():
    rows = np.concatenate([sample(day, day) for day in (451, 476, 477)])
    ref = dict(early=0., late=0., matched_first=0., matched_link=0.)
    flags = dict(farm_hub=ref, collector_wholesale=ref)
    stage = dict(total=8., again=8.)
    controls = dict(who=dict(onward=stage, last_relay=stage), repeat=dict(early=4., late=8., strict=flags))
    data = observe(rows, 1, 10, ENDS, controls)
    assert data["jobs"]["last_relay"]["person"]["any"] == 8.
    assert data["jobs"]["farm_hub"]["person"]["total"] == 0.
    stage["total"] = 3.
    with pytest.raises(AssertionError):
        observe(rows, 1, 10, ENDS, controls)


def test_recurring_duty_uses_full_flow_and_excludes_unobserved_only_from_conditional():
    from scripts.price_sale_day_summary import panel

    def summary(days, qty, outside):
        rows = np.concatenate([sample(k, k, qty=qty) for k in days])
        return dict(late=outside, jobs=dict(last_relay=dict(link=run(rows, pair=True))))

    seen = summary((451, 452, 453, 476, 477, 478), 4., 24.)
    absent = summary((451,), 100., 500.)
    novel = summary((476, 477, 478), 8., 48.)
    equal = panel([seen, absent, novel], "last_relay", "link", True)
    units = panel([seen, absent, novel], "last_relay", "link", False)
    assert (equal["products"], equal["observed"], equal["with_stable"]) == (3, 2, 1)
    assert equal["both_material_3"] == .5
    assert equal["stable_external"] == pytest.approx(1/6)
    assert units["both_material_3"] == pytest.approx(1/3)
    assert units["stable_external"] == pytest.approx(12/572)
    assert units["stable"] == equal["stable"] == 1
    zero = panel([absent], "last_relay", "link", False)
    assert zero["stable_external"] == 0.
    assert zero["both_material_3"] is None
    seen["jobs"]["last_relay"]["link"]["both_material_3"] = 13.
    with pytest.raises(ValueError):
        panel([seen], "last_relay", "link", True)


def test_tukku_and_collector_on_synthetic_supply_network():
    # A buys from four farms and supplies one wholesaler; C brings four more.
    # B sells to two merchants who each pass the product on to end users.
    rows = []
    for day in (451, 455, 462, 476, 482, 488):
        for j in range(8):
            row = sample(day, day, 5, qty=4.)
            row["route"][0, :5] = [j, 8 + int(j>=4), 10, 11+j%2, 13+j%2]
            row["first"] = (day-FIRST)*32 + 1+j
            row["second"] = (day-FIRST)*32 + 9+int(j>=4)
            row["penultimate"] = (day-FIRST)*32 + 11+j%2
            row["latest"] = (day-FIRST)*32 + 13+j%2
            rows.append(row)
    ref = dict(early=96., late=96., matched_first=96., matched_link=96.)
    no = dict(early=0., late=0., matched_first=0., matched_link=0.)
    flags = dict(farm_hub=no, collector_wholesale=ref)
    stage = dict(total=96., again=96.)
    controls = dict(who=dict(onward=stage, last_relay=stage), repeat=dict(early=96., late=96., strict=flags))
    data = observe(np.concatenate(rows), 1, 15, np.arange(1,51)*32, controls)
    test = data["jobs"]["collector_wholesale"]["link"]
    assert test["both_material_3"] == 96. and test["count_material_3"] == 2
    assert data["jobs"]["farm_hub"]["person"]["total"] == 0.
