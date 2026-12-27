from dataclasses import asdict
import json

import numpy as np
import pytest

from scripts.acceptance_history import digest
from scripts.measure_price_cycles import scaled_config
from scripts.price_scale_panel import common, load, periods


def make(root):
    root.mkdir()
    cfg = asdict(scaled_config(2111,"retail",64,10,30))
    c = dict(config=cfg,directory=str(root),workers=8,priority=64,every=2,
             scope="test",compressed=False,keep=[2],periods=2)
    assert cfg["active_acquaintances"]==cfg["acquaintances"]==30
    (root/"trial.json").write_text(json.dumps(c))
    meta = dict(config=cfg,history=[],scalars={},cycle=2)
    sample = root/"state_2"
    sample.mkdir()
    for folder in (root,sample):
        (folder/"checkpoint_latest.json").write_text(json.dumps(meta))
        np.savez(folder/"checkpoint_latest.npz",stock=np.array([[4.,7.]]))
    metrics = [dict(cycle=i,accepted_trade_count=8,proposed_trade_count=11,
                living_standard_mean=2.,living_standard_median=2.,living_standard_p10=2.,
                living_standard_gini=0.,fixed_basket_living_standard_median=1.2,
                production_total=100.,accepted_trade_volume=52.,value_weighted_rare_goods_monetary_share=.4,
                rare_goods_exchange_media_share=.5,production_time_value=5.,
                tce_cost_in_time_total=1.,spoilage_cost_in_time_total=2.) for i in [1,2]]
    times = [dict(cycle=i,step=5.,report=1.,write=w,total=6.+w,trades=8,
                  proposed=11,known=23.,live=True,saved=i==2) for i,w in [(1,0.),(2,5.)]]
    for key,rows in [("metrics",metrics),("timings",times)]:
        (root/(key+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    hashes = {k+"_sha256":digest(root/name) for k,name in dict(metrics="metrics.jsonl",
              times="timings.jsonl",state="checkpoint_latest.npz",meta="checkpoint_latest.json").items()}
    report = root/"result.json"
    report.write_text(json.dumps(dict(**c,**hashes,samples=times)))
    return report


def test_scale_accepts_only_consistent_matched_prefixes(tmp_path):
    a,b = make(tmp_path/"left"),make(tmp_path/"right")
    run = load(a)
    results = periods(*run[1:],10.)
    assert results["total"]["mean"]==8.5
    assert results["total"]["saved"]==results["total"]["within_goal"]==1
    assert results["total"]["tce_fraction"]==pytest.approx(.2)
    assert results["total"]["spoilage_fraction"]==pytest.approx(.4)
    assert common(run,load(b),10.)["states"][2]["equal"]
    changed = load(b)
    changed[1][0]["production_total"]+=.01
    with pytest.raises(ValueError,match="Changed outcome"):
        common(run,changed,10.)
    changed = load(b)
    changed[2][0]["saved"]=True
    with pytest.raises(ValueError,match="write schedule"):
        common(run,changed,10.)
    np.savez(b.parent/"state_2/checkpoint_latest.npz",stock=np.array([[4.,8.]]))
    with pytest.raises(ValueError,match="saved state"):
        common(run,load(b),10.)
    (a.parent/"metrics.jsonl").write_text("edited")
    with pytest.raises(ValueError,match="Different metrics"):
        load(a)



def test_scale_tail_replays_only_complete_pairs_and_never_retimes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from scripts import measure_price_cycles as scale
    root = tmp_path/"job"
    out = make(root)
    manifest = json.loads((root/"trial.json").read_bytes())
    # No subprocess or wall time needed to exercise a restart halfway between writes.
    class Model:
        config = manifest["config"]
        cycle = 2
        _native_basket_execution = {"selected":"optimized","rayon_workers":8}
        state = SimpleNamespace(friend_id=np.array([[1,2,-1]]))
        def step(self):
            self.cycle += 1
            return SimpleNamespace(accepted_trade_count=8,proposed_trade_count=11)
    monkeypatch.setattr(scale,"load_checkpoint",lambda _:Model())
    monkeypatch.setattr(scale,"check_live",lambda _:True)
    result = {"cycle":3,"accepted_trade_count":8,"proposed_trade_count":11}
    monkeypatch.setattr(scale,"_metrics_payload",lambda step,engine:result)
    path,stats = [root/p for p in ("metrics.jsonl","timings.jsonl")]
    original = path.read_bytes()
    path.write_bytes(original+json.dumps(result).encode()+b"\n")
    def recover(enabled=True):
        return scale.resume_trial(root,Model.config,5,manifest,out,recover=enabled)
    with pytest.raises(ValueError,match="journals"):
        recover()
    record = dict(cycle=3,known=2.,trades=8,proposed=11,step=5.,report=.5,write=0.,total=5.5,
                  saved=False,live=True)
    stats.write_bytes(stats.read_bytes()+json.dumps(record).encode()+b"\n")
    pair = [p.read_bytes() for p in (path,stats)]
    with pytest.raises(ValueError,match="journals"):
        recover(False)
    e,rows = recover()
    assert e.cycle==3 and rows[-1]==record
    assert [p.read_bytes() for p in (path,stats)]==pair
    result["proposed_trade_count"] = 12
    with pytest.raises(ValueError,match="after replay"):
        recover()
    result["proposed_trade_count"] = 11
    path.write_bytes(b" "+pair[0])
    with pytest.raises(ValueError,match="prefix"):
        recover()
    path.write_bytes(pair[0])
    stats.write_bytes(pair[1].replace(b'"total": 5.5',b'"total": 7.7'))
    with pytest.raises(ValueError,match="after replay"):
        recover()
    stats.write_bytes(pair[1][:-1])
    with pytest.raises(ValueError,match="Incomplete last record"):
        recover()
