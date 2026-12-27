import pytest

from scripts.price_shelf_friction import KEYS
from scripts.price_shelf_summary import metrics, report, LEADERS, STAGES


def example():
    return dict(dict.fromkeys(KEYS, 0), wanted=12, available=10,
                no_payment=2, no_room=1, no_overlap=2, refused=1,
                x_only=1, y_only=1, either=1, both_needed=1,
                net_x=2, net_y=2, net_both=4, price_open=4, strict_cost=3)


def test_disjoint_opportunities():
    counts = example()
    stats = metrics(counts)
    assert stats["cost_share"] == .3
    assert stats["matching"] == 7
    assert stats["cost_if_matching"] == pytest.approx(3/7)
    assert stats["acceptance_if_pay"] == 7/8
    for change in (dict(net_both=5),dict(no_room=2),dict(refused=0),
                   dict(late=-1),dict(strict_cost=5),dict(net_x=3),dict(price_open=3)):
        with pytest.raises(ValueError):
            metrics(dict(counts,**change))


def test_coincident_sellers_and_multiple_waivers_are_not_summed():
    supplier = [{stage:example() for stage in STAGES} for _ in range(30)]
    rows = [{"results":dict.fromkeys(LEADERS,supplier)}]
    out = report(rows)
    for k in LEADERS:
        assert out[k]["g0"]["consumption"]["counts"]["available"] == 10
        assert out[k]["all"]["both"]["counts"]["available"] == 600
        assert out[k]["rare"]["both"]["counts"]["net_both"] == 64
        assert out[k]["common"]["both"]["counts"]["either"] == 44
    assert metrics(dict.fromkeys(KEYS,0))["cost_share"] is None
