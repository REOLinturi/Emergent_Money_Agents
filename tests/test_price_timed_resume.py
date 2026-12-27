from dataclasses import asdict
import json

import pytest

from scripts.measure_price_cycles import scaled_config
from scripts import price_timed_resume as watch


def history(n=10):
    samples = [dict(cycle=i, step=4., report=1., write=(i%5==0)*6., live=True,
                    total=(11. if i%5==0 else 5.), saved=i%5==0, proposed=40, trades=31)
               for i in range(1,n+1)]
    return dict(periods=n, samples=samples, config=asdict(scaled_config(2039,"retail",10000,100,100)),
                native="lab", workers=8, priority=64, keep=[5,10,20], scope="trial",
                live_requested="1", compressed=False, every=5)


def test_separate_checkpoints_and_validation_cost():
    result = watch.account(history(5),history(15),74.)
    assert (result["first"],result["last"],result["copies"])==(6,15,[10])
    assert result["total"]["over_10"]==result["checkpoints"]["n"]==2
    assert result["total"]["mean"]==pytest.approx(6.2)
    assert result["checkpoints"]["mean"]==11.
    assert result["no_checkpoint"]["n"]==8
    assert result["no_checkpoint"]["mean"]==5.
    assert result["proposed"]==400 and result["settled"]==310
    assert result["measured"]==62. and result["outside_cycles"]==12.
    assert result["elapsed_per_cycle"]==7.4


def test_reject_incomplete_or_different_prefix():
    old, new = history(5), history()
    cfg = scaled_config(2039,"retail",10000,100,100)
    watch.validate(new,cfg,10,"lab")
    with pytest.raises(ValueError):
        watch.validate(new,cfg,5,"lab")
    with pytest.raises(ValueError):
        watch.validate(new,cfg,10,"production")
    with pytest.raises(ValueError):
        watch.validate(new,scaled_config(2039,"retail",10000,100,30),10,"lab")
    with pytest.raises(ValueError):
        watch.account(old,new,30.)
    for field, value in (("saved",True),("live",False),("cycle",7),("total",0.)):
        failed = history()
        failed["samples"][5][field] = value
        with pytest.raises(ValueError):
            watch.account(old,failed,34.)
    new["samples"][1]["proposed"]+=1
    with pytest.raises(ValueError):
        watch.account(old,new,34.)


def test_resume_requires_new_output_and_protects_snapshots(tmp_path, monkeypatch):
    folder, source, output = tmp_path/"model", tmp_path/"data.json", tmp_path/"time.json"
    old = dict(history(5),directory=str(folder))
    latest = dict(history(),directory=str(folder))
    source.write_text("before")
    monkeypatch.setattr(watch,"priority",lambda:64)
    monkeypatch.setenv("EM_PRICE_LIVE","1")
    monkeypatch.setattr(watch,"native_binary_path",lambda: "lab")
    monkeypatch.setattr(watch,"digest",lambda file: str(file))
    monkeypatch.setattr(watch,"load",lambda path: [old] if path.read_text()=="before" else [latest])
    checks = []
    def advance(root,cfg,cycles,interval,workers,out,resume,keep):
        checks.append((root,cfg.seed,cycles,interval,workers,out,resume,keep))
        out.write_text("after")
    monkeypatch.setattr(watch,"run",advance)
    clock = iter([1.,40.])
    monkeypatch.setattr(watch,"perf_counter",lambda:next(clock))
    with pytest.raises(ValueError):
        watch.resume(source,output,5,11)
    with pytest.raises(ValueError):
        watch.resume(source,source,5,10)
    with pytest.raises(ValueError):
        watch.resume(source,folder/"time.json",5,10)
    (folder/"state_20").mkdir(parents=True)
    with pytest.raises(ValueError):
        watch.resume(source,output,5,20)
    assert not checks
    watch.resume(source,output,5,10)
    assert checks==[(folder,2039,10,5,8,source,True,[5,10,20])]
    assert json.loads(output.read_text())["outside_cycles"]==8.
    with pytest.raises(ValueError):
        watch.resume(source,output,10,15)
