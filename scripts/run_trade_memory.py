"""Reproduce the 3000/30/100 control design with one inventory policy."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import run_long_simulation
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .run_stock_comparison import configurations, current_cycle, stock_config
    from .observe_stock_comparison import sample
else:
    from run_stock_comparison import configurations, current_cycle, stock_config
    from observe_stock_comparison import sample


def run(reference, dest, target, resume, inventory_bid_limit=False):
    baseline = json.loads((reference / "comparison.json").read_text(encoding="utf-8"))
    arm = "inventory_bid" if inventory_bid_limit else "memory"
    policy = "experimental_inventory_bid_limit" if inventory_bid_limit else "experimental_trade_memory"
    cfg = replace(configurations(2009)["wide"], **{policy: True})
    if asdict(cfg) != {**stock_config(baseline["configs"]["wide"]), policy: True}:
        raise ValueError("Reference settings differ")
    manifest = dict(reference=str(reference), config=asdict(cfg),
                    native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest())
    path = dest / f"{arm}.json"
    if resume:
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["config"] = stock_config(saved["config"])
        if saved != manifest:
            raise ValueError("Incompatible checkpoint")
    else:
        dest.mkdir(exist_ok=False, parents=True)
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    start = current_cycle(dest, cfg)
    with (dest / "runner.log").open("a", encoding="utf-8") as log:
        print(f"pid={os.getpid()} target_cycle={target} arm={arm}", file=log, flush=True)
        while start < target and not (dest / "pause").exists():
            count = min(10, target-start)
            print(f"starting chunk from_cycle={start} chunk_cycles={count}", file=log, flush=True)
            result = run_long_simulation(config=cfg, checkpoint_dir=dest,
                resume_from=dest if start else None, cycles=count, sample_every=1,
                checkpoint_every=5, compress_checkpoint=False)
            end = result["end_cycle"]
            if end != start+count or result["config"] != asdict(cfg):
                raise RuntimeError("Unexpected checkpoint")
            if inventory_bid_limit and end in (40, 150, 300, 490):
                snapshot = dest / f"state_{end}"
                snapshot.mkdir()
                for name in ("checkpoint_latest.json", "checkpoint_latest.npz"):
                    shutil.copyfile(dest / name, snapshot / name)
            print(f"long_run start={start} end={end} seconds={result['runtime_seconds']:.3f}",
                  file=log, flush=True)
            rows = sample(dest, end, asdict(cfg))
            if rows is None:
                raise RuntimeError("Missing or stale checkpoint")
            with (dest / "samples.jsonl").open("a", encoding="utf-8") as output:
                print(json.dumps(dict(cycle=end, goods=rows), allow_nan=False), file=output)
            start = end
            print(end, result["runtime_seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inventory-bid-limit", action="store_true",
                        help="Use the acting inventory bid limit instead of either round-trip guard.")
    args = parser.parse_args()
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    with AwakeGuard():
        run(args.reference, args.dest, args.target, args.resume, args.inventory_bid_limit)
