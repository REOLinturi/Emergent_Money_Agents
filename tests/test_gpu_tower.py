"""The transfer controls can be tested without borrowing a GPU."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from scripts.parallel_lab import tower


def fake_snapshot(root, i=100):
    folder = root / f"gpu_{i:07d}"
    folder.mkdir(parents=True)
    data = b"small-checkpoint"
    (folder/"body.bin").write_bytes(data)
    obj = dict(version=1, mode="Both", width=512, pages=8, cycle=i,
               config=asdict(tower.scaled_config(2161, "retail", 128, 100, 100)),
               bytes=len(data), sha256=tower.sha256(data).hexdigest())
    obj["manifest_sha256"] = tower.resident.fingerprint(obj)
    (folder/"manifest.json").write_text(json.dumps(obj))
    return folder


def test_sizes_and_ceiling_are_absolute_not_added_days():
    plan = tower.requirements(100_000, 225, 100)
    assert plan["generations"] == 3
    assert 10e9 < plan["device_bytes"] < plan["free_device_needed"]
    assert plan["free_disk_needed"] > 4*13e9
    assert tower.requirements(512, 201, 100, begin=101)["generations"] == 2
    assert tower.requirements(512, 200, 100, begin=100)["generations"] == 1
    for args in ((1_000_000, 10, 5), (102, 2, 1), (1000, 3001, 200),
                 (500, 3000, 0), (512, 110, 50, 5), (512, 110, 50, 14)):
        with pytest.raises(ValueError):
            tower.requirements(*args)


def test_no_recursive_overwrite_or_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(tower, "ROOT", tmp_path)
    for name in (None, "", "..", "../x", "a/path", "C:\\Windows", ".git", "a"*85):
        with pytest.raises(ValueError):
            tower.restricted(name)
    assert tower.restricted("bw-100_test") == tmp_path/"runs"/"bw-100_test"


def test_recover_latest_valid_snapshot_only(tmp_path):
    ok = fake_snapshot(tmp_path, 100)
    missing = fake_snapshot(tmp_path, 101)
    (missing/"body.bin").unlink()
    bad = fake_snapshot(tmp_path, 102)
    (bad/"body.bin").write_bytes(b"Small-checkpoint")
    wrong = fake_snapshot(tmp_path, 103)
    (wrong/"manifest.json").write_text('{"manifest_sha256":"wrong"}')
    (tmp_path/"gpu_0000104").mkdir()
    assert tower.latest(tmp_path)[0] == ok
    with pytest.raises(ValueError, match="payload"):
        tower.latest(tmp_path, 102)
    with pytest.raises(ValueError, match="metadata"):
        tower.latest(tmp_path, 103)
    with pytest.raises(FileNotFoundError):
        tower.latest(tmp_path, 101)


def test_fixed_seed_and_network_on_continuation(tmp_path, monkeypatch):
    monkeypatch.setattr(tower, "ROOT", tmp_path)
    folder = fake_snapshot(tmp_path/"runs"/"old")
    args = SimpleNamespace(resume="old", from_day=None, population=None, seed=None,
                           target=202, save=100)
    seed, plan, parent, meta = tower.plan_run(args)
    assert parent == folder and seed == 2161
    assert plan["from_day"] == 100 and plan["population"] == 128
    assert plan["goods"] == plan["active"] == 100
    assert meta["pages"] == plan["pages"] == 8
    for k, v in (("seed", 100), ("population", 350), ("target", 100)):
        with pytest.raises(ValueError):
            tower.plan_run(SimpleNamespace(**{**vars(args), k:v}))


def test_history_stops_at_snapshot_even_after_a_torn_write(tmp_path):
    old = tmp_path/"metrics.jsonl"
    new = tmp_path/"copy"
    old.write_bytes(b'{"cycle":1}\r\n{"cycle":2}\n{"cyc')
    tower.preserve_prefix(old, new, 2)
    assert new.read_bytes() == b'{"cycle":1}\r\n{"cycle":2}\n'
    with pytest.raises(FileExistsError):
        tower.preserve_prefix(old, new, 2)
    with pytest.raises(ValueError, match="Incomplete"):
        tower.preserve_prefix(old, tmp_path/"torn", 3)
    old.write_bytes(b'{"cycle":2}\n')
    with pytest.raises(ValueError, match="discontinuous"):
        tower.preserve_prefix(old, tmp_path/"jump", 1)


def test_device_proof_bound_to_code_binary_and_hardware():
    env = dict(code="a", native="b", gpu="Blackwell")
    proof = dict(complete=True, environment=env, bank="ok", unit=64, serial="ok", resume="ok")
    tower.guard_verified(env, proof)
    for key in env:
        with pytest.raises(RuntimeError):
            tower.guard_verified({**env, key:"unknown"}, proof)
    for key in proof:
        with pytest.raises(RuntimeError):
            tower.guard_verified(env, {**proof, key:None})


def test_launch_lock_released_even_when_a_worker_aborts(tmp_path):
    path = tmp_path/"lock"
    with pytest.raises(ValueError, match="abort"):
        with tower.worker_lock(path):
            with pytest.raises(RuntimeError, match="already owns"):
                with tower.worker_lock(path):
                    pytest.fail("unexpected lock")
            raise ValueError("abort")
    with tower.worker_lock(path):
        assert path.exists()


def test_check_refuses_windows_commit_shortage_and_low_vram(tmp_path, monkeypatch):
    plan = tower.requirements(20_000, 225, 100)
    cp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(
        memGetInfo=lambda: (plan["free_device_needed"], 1 << 35))))
    monkeypatch.setattr(tower, "ROOT", tmp_path)
    monkeypatch.setattr(tower.shutil, "disk_usage", lambda _: SimpleNamespace(free=1 << 40))
    ram = {"ram": 1 << 35, "commit": 0}
    monkeypatch.setattr(tower, "memory_windows", lambda:ram)
    with pytest.raises(RuntimeError, match="commit"):
        tower.preflight(cp, plan)
    ram["commit"] = 1 << 35
    assert not tower.preflight(cp, plan)["issues"]
    cp.cuda.runtime.memGetInfo = lambda: (plan["free_device_needed"]-1, 1 << 35)
    with pytest.raises(RuntimeError, match="VRAM"):
        tower.preflight(cp, plan)
    monkeypatch.setattr(tower.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match="disk"):
        tower.preflight(cp, plan)


def test_return_packet_excludes_inherited_days_and_separates_saves():
    report = dict(plan={"from_day": 100}, config={}, last_completed=102, run="trial",
                  status="complete", seed=2161, from_body="abc", environment={},
                  kernel="abc", archive="def", readout="a", allocation=100, startup=3,
                  seconds_since_start=6., archives=[])
    rows = [dict(cycle=i, living_standard_mean=3., living_standard_median=2.,
                 living_standard_gini=.15, retailer_share=.2, rare_goods_exchange_media_share=.22,
                 friction_share_of_output_value=.3) for i in (101, 102)]
    clocks = [dict(start=i, wall=3., device=1., save=1., network_seconds=.1,
                   accepted=100, stale=5, private_choices=[1, 2, 3], directed_trades=10,
                   layout={"mean": 5., "degree_vs_order":.2}) for i in (100, 101)]
    packet = tower.compact_result(report, rows, clocks, [])
    assert packet["start"]==101 and "compare_101_210" not in packet["intervals"]
    full = packet["intervals"]["full_lists"]
    assert full["one_way_fraction"]==.1 and full["day_without_disk"]==2.
    assert full["seconds_including_saves"]==6. and full["network_seconds_separate"]==.2
    with pytest.raises(ValueError):
        tower.compact_result(report, rows[::-1], clocks, [])
    with pytest.raises(ValueError):
        tower.compact_result(report, rows, clocks[:1], [])


def test_fresh_comparison_requires_same_origin_kernel_and_settings(monkeypatch):
    core = dict(seed=2161, kernel="day", readout="report", archive="codec", config={"x": 1})
    interval = dict(day_without_disk=2., device=1., mean_accepted=1200, means={"welfare":25.})
    ref = dict(**core, gpu="Laptop", native="a", runtime="day.py",
               flags=["exact"], pages=8, width=512, interval=interval)
    monkeypatch.setattr(tower, "reference_window", lambda _:ref)
    trial = dict(**core, schema=1, status="complete", start=1, through=210, from_body=None,
                 plan=dict(from_day=0, population=20000, active=100, goods=100, pages=8, width=512),
                 provenance=dict(gpu="Tower", runtime_source="day.py", native="b", flags=["exact","sm_120"]),
                 rows=[{"cycle":i+1} for i in range(210)], seconds=[1.]*210, saved_seconds=[0.]*210,
                 intervals={"compare_101_210":dict(interval, begin=101, end=210, count=110,
                            day_without_disk=1., device=.4, mean_accepted=1200)})
    actual = tower.compare({}, trial)
    assert actual["speedup"]==2 and actual["device_stage_speedup"]==2.5
    assert actual["delta_means"] == {"welfare":0}
    assert not actual["native_binary_matches"]
    for field in ("seed","kernel","config","archive","readout","from_body","start"):
        with pytest.raises(ValueError):
            tower.compare({}, dict(trial, **{field:"different"}))
    trial["seconds"][106]=0.
    with pytest.raises(ValueError,match="timing"):
        tower.compare({}, trial)


def test_history_is_matched_to_the_correct_simulation(tmp_path):
    saved = dict(cycle=1, production_total=200., stock_total=392., accepted_trade_count=7,
                 accepted_trade_volume=43., living_standard_mean=0.)
    source = tmp_path/"metrics"
    source.write_text(json.dumps({**saved,"living_standard_mean":1.2})+"\n",encoding="utf-8")
    tower.preserve_prefix(source, tmp_path/"ok", 1, [saved])
    with pytest.raises(ValueError,match="different run"):
        tower.preserve_prefix(source, tmp_path/"wrong", 1, [dict(saved,stock_total=391.)])
    with pytest.raises(ValueError,match="day history"):
        tower.preserve_prefix(source, tmp_path/"missing", 1, [])
    with pytest.raises(ValueError,match="source day"):
        tower.latest(tmp_path,0)
