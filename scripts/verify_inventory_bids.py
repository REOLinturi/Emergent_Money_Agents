"""Verify the native inventory bid policy against the archived manual intervention and fresh states."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.analytics import compute_monetary_aggregates
from emergent_money.long_run import load_checkpoint, _metrics_payload
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_private_gains import digest, fork, scan
    from .run_stock_comparison import configurations, stock_configs
else:
    from audit_private_gains import digest, fork, scan
    from run_stock_comparison import configurations, stock_configs


def verify(source, expected, recorded, *, paired_config=None):
    baseline = configurations(2009)["wide"]
    cfg = paired_config or replace(baseline, experimental_inventory_bid_limit=True)
    if source.config != (baseline if expected else cfg):
        raise ValueError("Unexpected source configuration")
    trace = scan(fork(source, cfg), restricted=False, compare_turns=paired_config is not None)
    ordinary = fork(source, cfg)
    metrics = _metrics_payload(ordinary.step(), ordinary)
    if digest(ordinary.state.stock) != trace["stock_sha256"]:
        raise AssertionError("Session trace differs from optimized cycle")
    if recorded and metrics != recorded:
        raise AssertionError("Changed metrics on replay")
    if expected and (trace["stock_sha256"] != expected["stock_sha256"]
                     or trace["inventory"]["counts"]["trades"] != expected["counts"]["surplus"]):
        raise AssertionError("Mismatch against the manual intervention")
    if sum(trace[s]["counts"]["trades"] for s in ("inventory", "consumption")) != metrics["accepted_trade_count"]:
        raise AssertionError("Incomplete trace")
    for stage in ("consumption", "inventory"):
        if "check" in trace[stage]["examples"]:
            raise AssertionError(trace[stage]["examples"]["check"])
    if cfg.experimental_inventory_bid_limit and "turn" in trace["inventory"]["examples"]:
        raise AssertionError(trace["inventory"]["examples"]["turn"])
    if paired_config is not None:
        # Sensitivity of the reported score only. No decisions or history are replayed with reduced TCE.
        tce = ordinary.state.market.periodic_tce_cost
        loss = np.array(trace["inventory"]["dominated_tce"])
        if np.any(loss > tce + 1e-8):
            raise AssertionError("Overlapping trades counted twice")
        trace["total_tce_by_good"] = tce.tolist()
        original = tce.copy()
        try:
            tce[:] = np.maximum(0., original - loss)
            trace["rare_share_without_dominated_tce"] = compute_monetary_aggregates(
                ordinary.state, ordinary.backend)[-1]
        finally:
            tce[:] = original
    return dict(**trace, metrics=metrics, matched_manual=bool(expected), matched_recorded=bool(recorded))


def main(args):
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    sha = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    if args.pairs:
        if __package__:
            from .run_inventory_pairs import paired_configs
        else:
            from run_inventory_pairs import paired_configs
        manifest = json.loads((args.pairs / "experiment.json").read_text(encoding="utf-8"))
        configs = paired_configs()
        if (manifest["native_sha256"] != sha or
                stock_configs(manifest["configs"]) != {name: asdict(cfg) for name, cfg in configs.items()}):
            raise ValueError("Wrong binary or pair configurations")
        report = dict(native_sha256=sha, arms={})
        for name, cfg in configs.items():
            folder = args.pairs / name
            recorded = [json.loads(row) for row in (folder / "metrics.jsonl").read_text().splitlines()]
            if [r["cycle"] for r in recorded] != list(range(1, manifest["target"]+1)):
                raise ValueError(f"Incomplete series: {name}")
            arm = report["arms"][name] = {}
            for n in (41, 151, 301, 491):
                source = load_checkpoint(folder / f"state_{n-1}")
                if source.cycle != n-1:
                    raise ValueError("Wrong checkpoint")
                arm[n] = verify(source, None, recorded[n-1], paired_config=cfg)
                print(name, n, arm[n]["inventory"]["counts"], flush=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        return
    report = dict(native_sha256=sha,
                  config=asdict(replace(configurations(2009)["wide"], experimental_inventory_bid_limit=True)),
                  cycles={})
    if args.run:
        recorded = [json.loads(row) for row in (args.run / "metrics.jsonl").read_text().splitlines()]
        cycles = [41, 151, 301, 491]
    else:
        manual = json.loads(args.manual.read_text())["cycles"]
        cycles = [40, 151, 301]
    for n in cycles:
        path = args.run / f"state_{n-1}" if args.run else args.states / f"stock_tce_wide_{n-1}"
        source = load_checkpoint(path)
        if source.cycle != n-1:
            raise ValueError("Wrong checkpoint")
        result = verify(source, None if args.run else manual[str(n)]["all_roles_unprotected"],
                        recorded[n-1] if args.run else None)
        report["cycles"][n] = result
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(n, result["inventory"]["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manual", type=Path, default=Path("experiment_results/producer_bid_checks.json"))
    parser.add_argument("--states", type=Path, default=Path("tmp"))
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument("--run", type=Path)
    runs.add_argument("--pairs", type=Path)
    with AwakeGuard():
        main(parser.parse_args())
