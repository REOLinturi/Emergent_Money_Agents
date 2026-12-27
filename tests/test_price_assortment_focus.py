import hashlib
import json

import pytest

from scripts.price_assortment_focus import check_leaders


def example():
    row = dict(prices={"trades": 23}, decisions={"trial": 4}, metrics={"count": 23},
               products=dict(top=[31, 900], focus=[.2, .8], share=[.7, .4], output=[5., 100.]))
    series = [dict(row, cycle=i) for i in range(451, 501)]
    trail = hashlib.sha256(json.dumps([row["metrics"], row["decisions"]], sort_keys=True).encode()*50)
    records = [dict(good=k, agents=1, first_agent=person, most_frequent=1.,
                    market_share=row["products"]["share"][k], time_share=row["products"]["focus"][k])
               for k, person in enumerate(row["products"]["top"])]
    return dict(results={k: records for k in ("actual", "earlier", "fastest")},
                trades=1150, decisions=trail.hexdigest()), series


def test_market_share_is_not_work_time():
    rec, series = example()
    assert check_leaders(rec, series, 2)[1]["lead_frequency"] == 1.
    rec["results"]["actual"][0]["market_share"] = .2
    with pytest.raises(AssertionError):
        check_leaders(rec, series, 2)


@pytest.mark.parametrize("event", ["missing", "id", "trace", "window", "empty", "units"])
def test_changed_production_window_fails(event):
    rec, series = example()
    if event=="missing":
        rec["results"]["earlier"].pop()
    if event=="id":
        series[0]["products"]["top"][1] = 32
    if event=="trace":
        series[3]["decisions"] = {"trial": 1}
    if event=="window":
        series[44]["cycle"] += 1
    if event=="empty":
        series[9]["products"]["output"][0] = 0.
    if event=="units":
        rec["trades"] -= 1
    with pytest.raises(ValueError):
        check_leaders(rec, series, 2)
