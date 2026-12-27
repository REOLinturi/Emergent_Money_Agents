"""Sample all goods at completed, quiescent chunk boundaries without changing a run."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.analytics import compute_good_snapshots
from emergent_money.long_run import load_checkpoint
from emergent_money.state import ROLE_RETAILER

if __package__:
    from .run_stock_comparison import stock_config
else:
    from run_stock_comparison import stock_config


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample(folder, cycle, cfg):
    metadata = folder / "checkpoint_latest.json"
    if read_json(metadata)["cycle"] != cycle:
        return None
    engine = load_checkpoint(folder)
    if engine.cycle != cycle or read_json(metadata)["cycle"] != cycle:
        return None
    if asdict(engine.config) != stock_config(cfg):
        raise ValueError(f"Unexpected configuration in {folder}")
    s = engine.state
    if not np.all(np.isfinite(s.stock)) or np.any(s.stock < 0):
        raise ValueError(f"Invalid inventory in {folder}")
    goods = compute_good_snapshots(state=s, backend=engine.backend, config=engine.config)
    rows = []
    for g in sorted(goods, key=lambda x: x.good_id):
        j = g.good_id
        retail = s.role[:, j] == ROLE_RETAILER
        rows.append(dict(
            id=j, rare=g.is_rare, quantity=g.monetary_score,
            value=g.value_weighted_monetary_score, media=g.exchange_media_score,
            purity=g.intermediation_purity_score, merchants=int(retail.sum()),
            both_ways=g.merchant_round_trip_breadth, stock=g.relative_stock,
            flow=g.relative_trade_flow, tce=g.relative_tce_loss,
            merchant_value=float(s.recent_inventory_inflow_value[retail, j].sum(dtype=np.float64)),
            merchant_units=float(s.recent_inventory_inflow[retail, j].sum(dtype=np.float64)),
        ))
    for key, name in (("quantity", "rare_goods_monetary_share"),
                      ("value", "value_weighted_rare_goods_monetary_share"),
                      ("media", "rare_goods_exchange_media_share")):
        total = sum(g[key] for g in rows)
        share = sum(g[key] for g in rows if g["rare"]) / total if total > 1e-6 else 0
        if abs(share - getattr(engine.history[-1], name)) > 1e-9:
            raise ValueError(f"Checkpoint mismatch: {folder} {cycle} {name}")
    return rows


def observe(root, dest, target, timeout):
    manifest = read_json(root / "comparison.json")
    if dest.exists():
        report = read_json(dest)
        if report["manifest"] != manifest or report["root"] != str(root):
            raise ValueError("Mismatched inputs")
    else:
        report = dict(root=str(root), manifest=manifest,
                      samples={arm: {} for arm in manifest["configs"]})
    deadline = time.monotonic() + timeout
    while True:
        for arm, cfg in manifest["configs"].items():
            folder = root / arm
            summary = folder / "summary.json"
            if not summary.exists():
                continue
            cycle = read_json(summary)["end_cycle"]
            archive = report["samples"][arm]
            if str(cycle) in archive:
                continue
            rows = sample(folder, cycle, cfg)
            if rows is not None:
                archive[str(cycle)] = rows
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
                tmp.replace(dest)
                print(arm, cycle, flush=True)
        if all(str(target) in a for a in report["samples"].values()):
            return
        if time.monotonic() >= deadline:
            return
        time.sleep(8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--timeout", type=int, default=0, help="Seconds to poll; 0 samples once.")
    args = parser.parse_args()
    _worker_setup(1)
    observe(args.root, args.dest, args.target, args.timeout)
