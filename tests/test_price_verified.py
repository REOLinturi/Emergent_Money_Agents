import numpy as np
import pytest

from scripts.acceptance_history import digest
from scripts.price_verified import (check_copy, drawdowns, journal_hashes, preserve, FIELDS_TO_REPORT,
                                    report_periods)


def make_state(d, stop=2000):
    p = {}
    for ext,label in (("json","meta"),("npz","state")):
        path = d/f"checkpoint_latest.{ext}"
        path.write_bytes(ext.encode())
        p[label+"_sha256"] = digest(path)
    return dict(directory=str(d),periods=stop,keep=[250],**p)


def test_archive_rejects_replacement_and_checks_bytes(tmp_path):
    trial = make_state(tmp_path)
    preserve(tmp_path, trial)
    dest = tmp_path/"state_2000"
    check_copy(dest,trial)
    with pytest.raises(FileExistsError):
        preserve(tmp_path,trial)
    (tmp_path/"checkpoint_latest.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        preserve(tmp_path,dict(trial,periods=3000))
    check_copy(dest,trial)
    with pytest.raises(ValueError):
        preserve(tmp_path,dict(trial,periods=250))


def test_unbroken_journal_prefix(tmp_path):
    f = tmp_path/"timings.jsonl"
    log = tmp_path/"metrics.jsonl"
    for path in (f,log):
        path.write_bytes(b"0\r\n"*250)
    assert journal_hashes(tmp_path,250)[250]["times_sha256"]==digest(f)
    f.write_bytes(b"0\r\n"*249 + b"0")
    with pytest.raises(ValueError):
        journal_hashes(tmp_path,250)


def rows():
    return [dict(**{k:q for k in FIELDS_TO_REPORT}, production_time_value=5.,
                 tce_cost_in_time_total=1.,spoilage_cost_in_time_total=2.)
            for q in (np.repeat([100.]*10+[10.,8.,9.,8.,10.,11.,10.]+[8.]*8,10))]


def test_downturns_exclude_initial_100_and_do_not_claim_recovery_at_end():
    r = drawdowns(rows())
    t = r["series"]["living_standard_mean"]
    assert t["counts"]["10"]==dict(count=2,recovered=1)
    assert t["counts"]["20"]==dict(count=2,recovered=1)
    assert t["events"][0]["peak"]["first"]==101
    assert t["events"][0]["low"]["first"]==111
    assert t["events"][0]["back"]["last"]==150
    assert t["events"][1]["back"] is None
    assert r["first"]["tce"]==.2 and r["first"]["spoilage"]==.4
    with pytest.raises(ValueError):
        drawdowns(rows(),10,10)


def test_full_contacts_after_start_and_fixed_save_schedule():
    data = rows()
    for i,r in enumerate(data):
        r["cycle"]=i+1
    t = [dict(known=100.,saved=i%5==0,total=2.,step=1.,report=.5,write=.5,
              trades=1,proposed=2)for i in range(1,251)]
    assert [s["accepted"] for s in report_periods(data,t)]==[100,150]
    t[-1]["known"]=99.999
    with pytest.raises(ValueError):
        report_periods(data,t)
    t[-1]["known"]=100.
    t[-1]["saved"]=False
    with pytest.raises(ValueError):
        report_periods(data,t)
