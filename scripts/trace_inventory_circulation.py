"""Reproduce the paired histories and capture accepted barter for an offline flow audit."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import _metrics_payload, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_basket_stock import run_optimized
    from .audit_trade_memory import fork, check_cycles
    from .run_inventory_pairs import paired_configs, stock_configs
else:
    from audit_basket_stock import run_optimized
    from audit_trade_memory import fork, check_cycles
    from run_inventory_pairs import paired_configs, stock_configs


START, END = 20, 50
TRADE = np.dtype([
    ("actor", "i4"), ("peer", "i4"), ("inventory", "?"), ("triangle", "?"),
    ("x", "i2"), ("y", "i2"), ("role_x", "i2"), ("role_y", "i2"),
    ("x_net", "f8"), ("y_net", "f8"), ("x_gross", "f8"), ("y_gross", "f8"),
])


def capture(source):
    engine = fork(source, source.config)
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    native = _load_native_search_module()
    s, c = engine.state, engine.config
    events = []
    after_prepare, after_production, after_close = [np.empty_like(s.stock) for _ in range(3)]
    counts = Counter()
    for a in range(c.population):
        for stage, post in enumerate((after_prepare, after_production)):
            run_optimized(engine, [(a, 2 * stage)])
            post[a] = s.stock[a]
            trace = []
            proposed, done, *_ = native.run_phenomenon_session_stage(
                runner, 1 if stage else 2, np.array([a], np.int32),
                c.goods * c.acquaintances, trace=trace)
            actual = [t for t in trace if t[3] == 0]
            if len(actual) != done or len(trace) != proposed:
                raise AssertionError("Incomplete trace")
            dominated = set()
            if stage:
                check_cycles(s, a, actual, counts, {}, dominated_indices=dominated)
            for i, t in enumerate(actual):
                x, slot, y = map(int, t[:3])
                b = int(s.friend_id[a, slot])
                if b < 0 or a == b or x == y:
                    raise AssertionError("Invalid dyad or goods")
                q, rate, incoming, outgoing = t[6:]
                events.append((a, b, stage, i in dominated, x, y, s.role[a, x], s.role[b, y],
                               q, q*rate, q/incoming, q*rate/outgoing))
        run_optimized(engine, [(a, 4)])
        after_close[a] = s.stock[a]
    return dict(trades=np.array(events, dtype=TRADE), opening=source.state.stock.copy(),
                after_prepare=after_prepare, after_production=after_production, after_close=after_close,
                closing=s.stock, spoilage=s.spoilage, tce=s.market.periodic_tce_cost)


def replay(folder, path, cfg, target):
    path.mkdir(exist_ok=True)
    recorded = [json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()[:END]]
    if [m["cycle"] for m in recorded] != list(range(1, END+1)):
        raise ValueError(f"Missing comparison data: {folder}")
    engine = (load_checkpoint(path) if (path / "checkpoint_latest.json").exists()
              else SimulationEngine.create(config=cfg))
    if engine.config != cfg:
        raise ValueError("Wrong saved state")
    for n in range(engine.cycle+1, target+1):
        data = capture(engine) if n >= START else None
        metrics = _metrics_payload(engine.step(), engine)
        if metrics != recorded[n-1]:
            raise AssertionError((folder.name, n, [k for k in metrics if metrics[k] != recorded[n-1][k]]))
        if data is not None:
            np.testing.assert_array_equal(data["closing"], engine.state.stock)
            np.testing.assert_array_equal(data["tce"], engine.state.market.periodic_tce_cost)
            if len(data["trades"]) != metrics["accepted_trade_count"]:
                raise AssertionError("Trade count disagrees")
            tmp = path / "pending.npz"
            np.savez(tmp, **data)
            tmp.replace(path / f"{n}.npz")
        if n == 19 or n % 5 == 0 or n == target:
            save_checkpoint(engine, path, compressed=False)
            print(folder.name, n, metrics["accepted_trade_count"], flush=True)


def run(root, dest):
    manifest = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    cfgs = paired_configs()
    if (manifest["native_sha256"] != hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
            or stock_configs(manifest["configs"]) != {name: asdict(c) for name, c in cfgs.items()}):
        raise ValueError("Wrong binary or design")
    dest.mkdir(parents=True, exist_ok=True)
    recorded = dest / "experiment.json"
    if recorded.exists() and json.loads(recorded.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Different capture parameters")
    recorded.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name in sorted(cfgs):
        replay(root / name, dest / name, cfgs[name], END)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    with AwakeGuard():
        run(args.root, args.dest)
