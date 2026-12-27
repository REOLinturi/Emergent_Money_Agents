"""Resumable paired trials of inventory bids or endogenous standardization."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import run_long_simulation
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .observe_stock_comparison import sample
    from .run_stock_comparison import configurations, current_cycle, stock_config, stock_configs
else:
    from observe_stock_comparison import sample
    from run_stock_comparison import configurations, current_cycle, stock_config, stock_configs


SEEDS = (2039, 2053)
STANDARDIZATION_SEEDS = (2063, 2081)
TARGET = 500
CHUNK = 10


def research_config(seed):
    """Accepted 3000/30/100 research baseline; v2 is only a comparison arm."""
    return replace(configurations(seed)["wide"], experimental_inventory_bid_limit=True)


def paired_configs():
    arms = {}
    for seed in SEEDS:
        arms[f"{seed}_v2"] = configurations(seed)["both"]
        arms[f"{seed}_inventory_bid"] = research_config(seed)
    return arms


def standardization_configs():
    arms = {}
    for seed in STANDARDIZATION_SEEDS:
        base = research_config(seed)
        if base.experimental_endogenous_standardization_strength != .5:
            raise ValueError("Expected the 0.50 research reference")
        arms[f"{seed}_control"] = base
        arms[f"{seed}_strength"] = replace(base, experimental_endogenous_standardization_strength=.75)
    return arms


def record_sample(folder, cycle, cfg):
    if not cycle or cycle % CHUNK:
        return
    path = folder / f"goods_{cycle}.json"
    if path.exists():
        return
    rows = sample(folder, cycle, asdict(cfg))
    if rows is None or len(rows) != cfg.goods:
        raise RuntimeError(f"Incomplete sample: {folder} at {cycle}")
    if cycle in (40, 150, 300, 490):
        snapshot = folder / f"state_{cycle}"
        snapshot.mkdir(exist_ok=True)
        for name in ("checkpoint_latest.json", "checkpoint_latest.npz"):
            shutil.copyfile(folder / name, snapshot / name)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def run(root, resume, standardization=False):
    if getattr(_load_native_search_module(), "BASKET_INVENTORY_BID_ABI", 0) != 1:
        raise RuntimeError("Select the isolated inventory bid build")
    configs = standardization_configs() if standardization else paired_configs()
    seeds = STANDARDIZATION_SEEDS if standardization else SEEDS
    manifest = dict(native_sha256=hashlib.sha256(native_binary_path().read_bytes()).hexdigest(),
                    seeds=list(seeds), target=TARGET, chunk=CHUNK,
                    configs={name: asdict(cfg) for name, cfg in configs.items()})
    path = root / "experiment.json"
    if resume:
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["configs"] = stock_configs(saved["configs"])
        if saved != manifest:
            raise ValueError("Incompatible experiment or native build")
    else:
        root.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cycles = {}
    for name, cfg in configs.items():
        folder = root / name
        folder.mkdir(exist_ok=True)
        cycles[name] = current_cycle(folder, cfg)
        record_sample(folder, cycles[name], cfg)
    with (root / "runner.log").open("a", encoding="utf-8") as log:
        print(f"pid={os.getpid()} target={TARGET} resume={resume}", file=log, flush=True)
        while min(cycles.values()) < TARGET and not (root / "pause").exists():
            name = min(cycles, key=cycles.get)
            folder, cfg, start = root / name, configs[name], cycles[name]
            count = min(CHUNK - start % CHUNK, TARGET - start)
            result = run_long_simulation(config=cfg, checkpoint_dir=folder,
                resume_from=folder if start else None, cycles=count, sample_every=1,
                checkpoint_every=5, compress_checkpoint=False)
            end = result["end_cycle"]
            execution = result["native_basket_execution"] or {}
            if (end != start + count or result["config"] != asdict(cfg)
                    or execution.get("selected") != "optimized" or execution.get("rayon_workers") != 8):
                raise RuntimeError(f"Unexpected run state in {folder}")
            record_sample(folder, end, cfg)
            cycles[name] = end
            line = f"{datetime.now(timezone.utc).isoformat()} {name} {end} {result['runtime_seconds']:.3f}"
            print(line, file=log, flush=True)
            print(line, flush=True)
        print("finished" if min(cycles.values()) == TARGET else "paused", cycles, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--standardization", action="store_true",
                        help="Use the inventory-bid reference for both arms; vary only 0.50 vs 0.75")
    args = parser.parse_args()
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    with AwakeGuard():
        run(args.root, args.resume, args.standardization)
