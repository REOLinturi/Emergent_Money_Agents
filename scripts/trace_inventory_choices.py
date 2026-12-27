"""Observe pre-commit inventory finalists. Abort on any change to the original trades."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload, save_checkpoint, load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .run_inventory_pairs import research_config, SEEDS, stock_config
    from .trace_inventory_circulation import START, END
else:
    from run_inventory_pairs import research_config, SEEDS, stock_config
    from trace_inventory_circulation import START, END


FIELDS = ("index g offer peer score stock need role bid ask pay_ask live base q base_q rate "
          "sales production limit no_pay no_pay_q").split()
TRADE_KEYS = "actor peer inventory x y x_net y_net x_gross y_gross".split()
STRIDE = 10


def audit(rows, trades, n, stride):
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite finalist")
    r = dict(zip(FIELDS, rows.T, strict=True))
    index = r["index"].astype(int)
    expected = np.flatnonzero((trades["inventory"] == 1) & (trades["actor"] % stride == (n-1) % stride))
    chosen = r["g"] == trades["x"][index]
    np.testing.assert_array_equal(index[chosen], expected)
    np.testing.assert_array_equal(r["peer"][chosen], trades["peer"][expected])
    np.testing.assert_array_equal(r["offer"][chosen], trades["y"][expected])
    np.testing.assert_array_equal(r["q"][chosen], trades["x_net"][expected])
    np.testing.assert_allclose((r["rate"]*r["q"])[chosen], trades["y_gross"][expected], rtol=1e-12)
    if np.any(np.diff(index*30 + r["g"]) <= 0):
        raise AssertionError("Duplicate or unordered finalist")
    best = np.maximum.reduceat(r["score"], np.flatnonzero(np.diff(index, prepend=-1)))
    np.testing.assert_array_equal(best, r["score"][chosen])
    if np.any(r["base_q"] > r["q"]) or np.any(r["q"][chosen] <= 0):
        raise AssertionError("Inconsistent shadow plan")
    return dict(decisions=len(expected), finalists=len(index), feasible=int((r["q"] > 0).sum()))


def capture(pairs, trace, dest, seed, manifest, ref):
    name = f"{seed}_inventory_bid"
    cfg = research_config(seed)
    if stock_config(manifest["configs"][name]) != asdict(cfg):
        raise ValueError("Wrong baseline")
    path = dest / name
    path.mkdir(parents=True, exist_ok=True)
    metrics = (pairs / name / "metrics.jsonl").read_text().splitlines()
    engine = (load_checkpoint(path) if (path / "checkpoint_latest.json").exists()
              else SimulationEngine.create(config=cfg))
    if engine.cycle not in (0, START-1) or engine.config != cfg:
        raise ValueError("Wrong replay start")
    checksum = hashlib.sha256()
    counts = {}
    for n in range(engine.cycle+1, END+1):
        if n == START:
            engine._inventory_choice_stride = STRIDE
        if _metrics_payload(engine.step(), engine) != json.loads(metrics[n-1]):
            raise AssertionError((name, n, "metrics mismatch"))
        if n == START-1:
            save_checkpoint(engine, path, compressed=False)
        if n < START:
            continue
        file = trace / name / f"{n}.npz"
        checksum.update(hashlib.sha256(file.read_bytes()).digest())
        rows = engine._inventory_choices.reshape(-1, len(FIELDS))
        with np.load(file) as data:
            t = data["trades"]
            np.testing.assert_array_equal(engine._inventory_trades.reshape(-1, len(TRADE_KEYS)),
                                          np.column_stack([t[k] for k in TRADE_KEYS]))
            np.testing.assert_array_equal(engine.state.stock, data["closing"])
            np.testing.assert_array_equal(engine.state.market.periodic_tce_cost, data["tce"])
            counts[n] = dict(trades=len(t), **audit(rows, t, n, STRIDE))
        np.save(path / f"{n}.npy", rows)
        if n % 5 == 0:
            print(name, n, counts[n], flush=True)
    if checksum.hexdigest() != ref["arms"][name]["trace_sha256"]:
        raise AssertionError("Wrong trace")
    return dict(sha256=checksum.hexdigest(), cycles=counts)


def run(pairs, trace, dest, reference):
    result = dict(native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
                  stride=STRIDE, fields=FIELDS, arms={})
    manifest = json.loads((pairs / "experiment.json").read_text())
    ref = json.loads(reference.read_text())
    if manifest != ref["experiment"]:
        raise ValueError("Wrong reference")
    for seed in SEEDS:
        result["arms"][f"{seed}_inventory_bid"] = capture(pairs, trace, dest, seed, manifest, ref)
        (dest / "capture.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pairs", "trace", "dest"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--reference", type=Path, default=Path("experiment_results/inventory_circulation_20_50.json"))
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.pairs, args.trace, args.dest, args.reference)
