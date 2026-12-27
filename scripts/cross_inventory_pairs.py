"""Replay cycle 41 with each rule from each paired cycle-40 state."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.analytics import _good_metric_arrays
from emergent_money.long_run import _metrics_payload, load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_trade_memory import fork
    from .run_inventory_pairs import paired_configs, stock_configs
else:
    from audit_trade_memory import fork
    from run_inventory_pairs import paired_configs, stock_configs


def cross(root):
    configs = paired_configs()
    manifest = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    if manifest["native_sha256"] != sha or stock_configs(manifest["configs"]) != {k: asdict(c) for k, c in configs.items()}:
        raise ValueError("Wrong binary or design")
    report = dict(native_sha256=sha, from_cycle=40, states={})
    for name, cfg in configs.items():
        folder = root / name
        source = load_checkpoint(folder / "state_40")
        if source.config != cfg or source.cycle != 40:
            raise ValueError("Wrong initial state")
        recorded = json.loads((folder / "metrics.jsonl").read_text().splitlines()[40])
        arms = report["states"][name] = {}
        for policy in ("v2", "inventory_bid"):
            engine = fork(source, configs[f"{cfg.seed}_{policy}"])
            metrics = _metrics_payload(engine.step(), engine)
            if engine.cycle != 41 or (engine.config == cfg and metrics != recorded):
                raise AssertionError("Unexpected cycle or failed historical replay")
            goods = _good_metric_arrays(engine.state, engine.backend, include_local_diagnostics=False)
            row = arms[policy] = {"metrics": metrics}
            for group, mask in (("rare", goods["is_rare"]), ("other", ~goods["is_rare"])):
                row[group] = {key: float(goods[key][mask].mean()) for key in (
                    "relative_tce_loss", "relative_trade_flow", "relative_stock",
                    "network_circulation_breadth", "inventory_acceptance_share", "exchange_media_score")}
            print(name, policy, metrics["rare_goods_exchange_media_share"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    with AwakeGuard():
        result = cross(args.root)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
