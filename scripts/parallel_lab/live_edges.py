"""Small end-to-end gates before large CUDA / CPU trials.

These are decision and state tests, never speed measurements. A listing
delay and a news delay have their own semantic control, not exact parity.
"""
import argparse
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import tempfile

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _atomic_write_json, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority, read_control
from scripts.measure_price_cycles import scaled_config
from scripts.parallel_lab.compare import paired
from scripts.parallel_lab.screen import set_variant
from scripts.price_search_continuity import compare_engines


CASES = (
    (17, 64, 16, "retail"), (41, 65, 33, "buffer-hold"), (132, 100, 100, "retail"),
    (131, 127, 33, "stocked-hold"), (129, 128, 128, "stocked-hold"),
    (101, 100, 100, "buffer-hold"),
)

CPU = "cpu32+index+back+defer+joint+linear+precise+obs+signs+both"
GPU = "gpu64+pipe+index+back+defer+linear+precise+obs+signs+both+table+sparse+fused"
VARIANTS = (
    CPU+"+joined", GPU+"+joined", GPU+"+joined+cap1", CPU+"+hcpu", CPU+"+hcuda",
    CPU+"+howner", CPU+"+howner+limit1", GPU+"+howner",
    CPU.replace("cpu32", "cpu1")+"+draft+follow+bound+shopping",
)


def test_one(spec, tag, index, control, args, folder):
    set_variant(tag)
    os.environ["EM_LAB_VERIFY"] = "1"
    n, g, k, rule = spec
    seed = 62000+index
    cfg = scaled_config(seed, rule, n, g, k)
    if index == 1:
        cfg = replace(cfg, initial_transparency=1.)
    if index == 3:
        cfg = replace(cfg, use_value_price_floor_fraction=0.)
    models = {k:SimulationEngine.create(cfg) for k in ("control", "candidate")}
    summary = dict(variant=tag, seed=seed, population=n, goods=g, peers=k, rule=rule,
                   tried=0, accepted=0, capacity_fallback=0, groups=0, max_owners=0)
    hashes = sha256()
    restart = args.steps // 2
    for i in range(args.steps):
        record = paired(models, control, args, folder, dict.fromkeys(models), i)
        tally = record["tally"]
        hashes.update(bytes.fromhex(record["trace"]))
        summary["tried"] += record["attempts"]
        summary["accepted"] += record["accepted"]
        summary["capacity_fallback"] += tally[2] if tag.startswith("gpu") else 0
        if "groups" in record:
            counts = record["groups"]
            if counts[1] != n or not 1 <= counts[2] <= int(os.environ.get("EM_LAB_LIMIT", "32")):
                raise RuntimeError("Missing or repeated owners")
            if ("hcpu" in tag) != (counts[6] == counts[7] == 0):
                raise RuntimeError("Unexpected device")
            summary["groups"] += counts[0]
            summary["max_owners"] = max(summary["max_owners"], counts[2])
        if i+1 == restart:
            save_checkpoint(models["candidate"], folder, compressed=False)
            models["candidate"] = load_checkpoint(folder)
            compare_engines(*models.values(), i+1, saved=True)
    return dict(**summary, restart=restart, trace=hashes.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8, choices=(1, 2, 4, 8))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("Use two or more steps")
    args.mode = "audit"
    _worker_setup(args.workers)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    control = read_control(args.control.resolve())
    if digest(native_binary_path()) == digest(args.control):
        raise ValueError("Reference and candidate must differ")
    data = dict(scope=__doc__, script=digest(Path(__file__)), steps=args.steps,
                workers=args.workers, priority=priority(), binary=digest(native_binary_path()),
                kernels={p:digest(Path(__file__).with_name(p)) for p in ("offers.cu", "owner.cu", "history.cu")},
                control=digest(args.control), cases=[])
    with AwakeGuard():
        for i, spec in enumerate(CASES):
            hashes = set()
            for tag in VARIANTS:
                with tempfile.TemporaryDirectory(dir="tmp") as work:
                    print(i, tag, flush=True)
                    row = test_one(spec, tag, i, control, args, Path(work))
                    hashes.add(row["trace"])
                    data["cases"].append(row)
            if len(hashes) != 1:
                raise AssertionError("Mismatching decision digests")
            _atomic_write_json(args.out, data)
    if not any(r["capacity_fallback"] for r in data["cases"] if "cap1" in r["variant"]):
        raise AssertionError("No forced overflow")


if __name__ == "__main__":
    main()
