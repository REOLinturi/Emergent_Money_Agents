import hashlib
import json

import numpy as np
import pytest

from emergent_money.config import SimulationConfig
from emergent_money.dashboard import DashboardController
from emergent_money.liquidity import LiquidityArchive, validate_windows
from emergent_money.service import SimulationService
from scripts.anticipatory_payments import buyers, cohort
from scripts.export_payment_dashboard import render
from scripts.publish_liquidity import pack
from scripts.trace_inventory_choices import FIELDS
from scripts.trace_inventory_circulation import TRADE


def example():
    return dict(start=6, end=10, n=[4, 8], unique=[2, 1], recent_unique=[1, 0],
                work=[9., 7.], purchase=dict(cycle=6, eligible=[4, 2], extra=[2, 0],
                                            strict=[1, 0], spent=[1, 0], essential=[0, 0]))


def test_audit_survives_extension_but_not_changed_seed_or_log(tmp_path):
    obj = LiquidityArchive(tmp_path)
    cfg = dict(goods=2, seed=3)
    assert obj.read(cfg, 10) == {"windows": []}
    prefix = b"original\n"
    f = tmp_path/"metrics.jsonl"
    f.write_bytes(prefix)
    path = tmp_path/"payment_audit.json"
    path.write_text(json.dumps(dict(version=1, config=cfg, cycle=10, bytes=len(prefix),
                                    sha256=hashlib.sha256(prefix).hexdigest(), windows=[example()])))
    assert obj.read(cfg, 10)["windows"] == [example()]
    assert obj.read(dict(cfg, seed=4), 10)["windows"] == []
    f.write_bytes(prefix+b"more")
    assert obj.read(cfg, 11)["windows"] == [example()]
    f.write_bytes(b"replacement")
    assert obj.read(cfg, 11)["windows"] == []
    path.write_text("{")
    assert "error" in obj.read(cfg, 12)


def test_refuse_impossible_counts_or_sample_dates():
    w = example()
    for change in (dict(unique=[0,0]), dict(n=[1,-1]), dict(end=11), dict(work=[np.nan, 0])):
        with pytest.raises(ValueError):
            validate_windows([dict(w, **change)], 2, 10)
    with pytest.raises(ValueError):
        validate_windows([w,w], 2, 10)
    w["purchase"].update(outlay=[10., 4.], increment=[1.5, 0.])
    validate_windows([w], 2, 10)
    for bad in ([11., 0.], [1., 1.], [1., np.inf]):
        with pytest.raises(ValueError):
            validate_windows([dict(w, purchase=dict(w["purchase"], increment=bad))], 2, 10)
    w["purchase"]["essential"][0] = 2
    with pytest.raises(ValueError):
        validate_windows([w], 2, 10)


def test_live_scores_are_passive_with_no_imaginary_payments():
    cfg = SimulationConfig(population=24, goods=8, acquaintances=5, active_acquaintances=5,
                           demand_candidates=3, supply_candidates=3)
    service = SimulationService.create(cfg)
    controller = DashboardController(service)
    try:
        service.step(2)
        assert controller.get_progress_payload()["current_cycle"] == 2
        data = controller.get_liquidity_payload()
        assert data["windows"] == [] and data["cycle"] == 2
        top = controller.get_goods_payload(limit=2, sort_by="exchange_media_score")
        assert len(top) == 2 and len(controller._media_goods) == 8
        assert service.engine.cycle == 2
        goods = service.get_goods_snapshot(8, "circulation_score")
        loss = np.log1p([g.relative_tce_loss for g in goods])
        if loss.max() > 0:
            np.testing.assert_allclose([g.exchange_media_score for g in goods],
                                       [g.circulation_score for g in goods] * (loss/loss.max()))
        controller.reset({"config": {"goods": 6}})
        controller.step(2)
        assert len(controller.get_goods_payload(sort_by="exchange_media_score")) == 6
    finally:
        controller.close()


def test_memory_identification_excludes_replenishment_and_requires_surviving_choice():
    past = np.zeros(2, dtype=TRADE)
    past["actor"] = [0,1]
    past["y"] = 2
    trades = np.zeros(4, dtype=TRADE)
    trades["actor"] = [0,0,1,1]
    trades["inventory"] = [False,True,True,True]
    trades["x"] = [5,2,2,2]
    trades["y"] = [2,3,3,4]
    rows = np.zeros((5,len(FIELDS)))
    rows[:,FIELDS.index("index")] = [1,1,2,2,3]
    rows[:,FIELDS.index("g")] = [2,3,2,3,2]
    rows[:,FIELDS.index("q")] = 2
    rows[:,FIELDS.index("no_pay_q")] = [0,2,0,2,1]
    i, diff, flags, _ = cohort(rows, trades, past)
    assert i.tolist() == [1,2,3] and diff.tolist() == [2,2,1]
    assert flags["extra"].tolist() == [False,True,True]
    assert flags["strict"].tolist() == [False,True,False]
    people = buyers(trades, i, flags, 2)
    assert people["rare"]["extra"] == dict(orders=2, agents=1, repeated=1, maximum=2)
    assert people["other"]["extra"]["agents"] == 0


def test_offline_export_escapes_embedded_text_and_preserves_audit():
    runs = [dict(label="</script><img>", windows=[example()])]
    page = render(runs)
    encoded = page.split('id="dashboardArchive">', 1)[1].split("</script>", 1)[0]
    assert "<img>" not in encoded and json.loads(encoded) == runs


def test_published_windows_use_increment_not_whole_outlay():
    pay = dict(n=[2, 4], unique=[1, 0], recent_unique=[1, 0], work=[0.1, 0.3])
    payments = {"0": {"cycles": {"6": pay, "10": pay}}}
    orders = {"0": dict(before=dict(n=[6, 8], value=[16., 40.]),
                         extra=dict(n=[2, 0], value=[10., 0.], extra_value=[1.25, 0.],
                                    spend=[1, 0], essential=[0, 0]), strict=dict(n=[1, 0]))}
    windows = pack(payments, orders)
    validate_windows(windows, 2, 10)
    assert windows[0]["n"] == [4, 8]
    p = windows[0]["purchase"]
    assert p["outlay"] == [16., 40.] and p["increment"] == [1.25, 0.]
    assert "purchase" not in pack(payments, {})[0]


def test_distinct_agents_cannot_exceed_population_or_eligible_buyers():
    w = example()
    w["purchase"]["people"] = {"rare": dict(before=4, extra=2, strict=1)}
    validate_windows([w], 2, 10, 4)
    with pytest.raises(ValueError):
        validate_windows([w], 2, 10, 3)
    w["purchase"]["people"]["rare"]["strict"] = 3
    with pytest.raises(ValueError):
        validate_windows([w], 2, 10, 4)
