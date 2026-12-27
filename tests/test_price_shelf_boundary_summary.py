from collections import Counter

import pytest

from scripts.price_shelf_boundaries import FIELDS
from scripts.price_shelf_boundary_summary import check, metrics, report


def sample():
    row = dict.fromkeys(FIELDS, 0)
    row.update(visits=5, first_target=4, first_stocked=4, first_barter=2,
               initial_deal=1, closed=1, still_wanted=3, initially_acceptable=1,
               both_stocked=2, new_target=1, missed=1, missed_depleted=1,
               missed_paid_elsewhere=1, missed_one=1, missed_only_common=1,
               last_rare_waiver=2, last_g0_waiver=1, last_common_waiver=2,
               last_y_waiver=3)
    return row


def test_overlapping_payments_not_counted_twice():
    row = sample()
    check(row, {"available":3, "net_y":3})
    assert metrics(row)["spare_either"] == 1
    assert metrics(row)["unfilled"] == 1/3
    assert metrics(row)["paid_elsewhere"] == 1.
    with pytest.raises(ValueError, match="categories"):
        check({**row, "last_common_waiver":0}, {"available":3, "net_y":3})
    with pytest.raises(ValueError, match="Impossible payment"):
        check({**row, "last_rare_waiver":3, "last_common_waiver":3,
               "last_g0_only_y":1}, {"available":3, "net_y":3})


def test_verify_closing_against_previous_measurement():
    with pytest.raises(ValueError, match="Closing"):
        check(sample(), {"available":3, "net_y":2})
    with pytest.raises(ValueError, match="Incorrect partition"):
        check({**sample(), "missed":3}, {"available":3, "net_y":3})


def test_pool_only_same_supplier_rule_with_zero_denominators():
    zero = Counter(dict.fromkeys(FIELDS, 0))
    assert metrics(zero)["unfilled"] is None
    data = {leader:[{"inventory":sample() if g < 8 and leader == "fastest" else zero,
                     "consumption":zero} for g in range(30)] for leader in ("earlier", "fastest")}
    table = report([data, data])
    assert table["fastest"]["rare"]["inventory"]["counts"]["missed"] == 16
    assert table["fastest"]["all"]["both"]["counts"]["missed"] == 16
    assert table["fastest"]["g0"]["consumption"]["unfilled"] is None
    assert table["earlier"]["all"]["both"]["counts"]["missed"] == 0
