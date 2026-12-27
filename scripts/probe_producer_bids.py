"""One-turn-at-a-time diagnostic, not a production pricing rule or a new saved economy."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_trade_memory import fork, trace_branch
    from .run_stock_comparison import stock_config
else:
    from audit_trade_memory import fork, trace_branch
    from run_stock_comparison import stock_config


def main(args):
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    previous = json.loads(args.audit.read_text(encoding="utf-8"))
    sha = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    if sha != previous["native_sha256"]:
        raise ValueError("Select the trade memory build")
    report = dict(native_sha256=sha, source=str(args.audit), cycles={})
    for n in (40, 151, 301):
        source = load_checkpoint(args.states / f"stock_tce_wide_{n-1}")
        if source.cycle != n-1 or asdict(source.config) != stock_config(previous["config"]):
            raise ValueError("Wrong saved state")
        rows = report["cycles"][n] = {}
        for mode in ("memory", "wide", "v2"):
            cfg = replace(source.config, experimental_trade_memory=mode == "memory",
                          experimental_no_roundtrip=mode == "v2")
            baseline = trace_branch(fork(source, cfg), mode)
            if baseline["stock_sha256"] != previous["cycles"][str(n)][mode]["stock_sha256"]:
                raise AssertionError("Original decision path changed")
            rows[mode+"_baseline"] = baseline["counts"]
            if mode == "memory":
                rows["memory_at_cap"] = baseline["examples"].get("at_cap", [])
            scan = trace_branch(fork(source, cfg), mode, bid_limit="producer")
            rows[mode] = scan
            print(n, mode, scan["counts"], flush=True)
            if mode == "wide":
                rows["all_roles_unprotected"] = trace_branch(fork(source, cfg), mode, bid_limit="all")
                print(n, "all", rows["all_roles_unprotected"]["counts"], flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--states", type=Path, default=Path("tmp"))
    with AwakeGuard():
        main(parser.parse_args())
