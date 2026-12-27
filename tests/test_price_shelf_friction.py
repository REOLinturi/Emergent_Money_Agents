import numpy as np
import pytest

from scripts.price_shelf_friction import classify, REASONS


def data(**changes):
    defaults = dict(x=0, wants=True, out=False, pay=True, joint=True, margin=False,
                    existing=0., attempts=3, maximum=100)
    defaults.update(changes)
    return {k:np.array([v]) for k,v in defaults.items()}


@pytest.mark.parametrize("expected,changes,bits", [
    ("no_payment", dict(pay=False,joint=False), "000000"),
    ("no_room", dict(joint=False), "000000"),
    ("no_overlap", {}, "000000"),
    ("refused", {}, "100000"),
    ("small", {}, "110000"),
    ("both_needed", {}, "110010"),
    ("x_only", {}, "111010"),
    ("y_only", {}, "110110"),
    ("either", {}, "111110"),
    ("leg_only", {}, "111000"),
    ("actual", dict(existing=1.,margin=True), "111111"),
    ("late", dict(attempts=100), "100000"),
])
def test_one_witness_per_basket_per_supplier(expected, changes, bits):
    d=classify(data(**changes), np.array([int(c) for c in bits]))
    assert [k for k in (*REASONS,"late") if d[k][0]]==[expected]
    assert d["strict_cost"][0] == (expected in ("both_needed","x_only","y_only","either"))
    if expected=="either":
        assert d["net_x"][0] and d["net_y"][0] and d["net_both"][0]


def test_witness_requires_goods_and_offer():
    for field in ("out","joint","wants"):
        with pytest.raises(ValueError):
            classify(data(**{field:field=="out"}),np.array([1,1,1,0,1,0]))
    with pytest.raises(ValueError):
        classify(data(),np.zeros(5))
    with pytest.raises(ValueError):
        classify(data(),np.array([1,0,1,0,1,0]))
    assert not any(classify(data(wants=False,pay=False,joint=False),
                            np.zeros(6))[k][0] for k in REASONS)
