"""Measure possible invalidations along actual, unmodified serial decisions.

These are dependency exposure rates and NOT actual retries or a speed forecast.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live, priority

COLS = ["own", "peer", "published", "link", "gate", "traded_cell"]


def dependencies(data, width):
    starts = np.arange(len(data)) // width * width
    changed = data[:,:6] > starts[:,None]
    own, peer, published, link, gate, cell = changed.T
    result = dict(width=width, by_cause=dict(zip(COLS, changed.sum(axis=0).tolist())))
    loads = np.maximum(1, data[:,6].astype(np.int64))
    for label, blocked in [("whole",own|peer),("gates",own|published|link|gate|cell),
                           ("cell_only",own|published|cell),("direct",own|published)]:
        result[label] = dict(turns=int(blocked.sum()), attempt_weight=float(loads[blocked].sum()/loads.sum()))
    return result


def observe(path):
    engine = load_checkpoint(path)
    snap = engine.step()
    if not check_live(engine):
        raise AssertionError("Live ranking required")
    data = engine._parallel_deps.reshape(-1,9)
    if (len(data) != engine.config.population or data[:,6].sum()!=snap.proposed_trade_count
            or data[:,7].sum()!=snap.accepted_trade_count
            or np.any(data[:,:6] > np.arange(len(data))[:,None])):
        raise AssertionError("Inconsistent trace")
    stats = [dependencies(data,k) for k in (2,4,8,16,32,64,128)]
    print(path,[[s["width"]]+[round(s[t]["attempt_weight"],3) for t in
           ("whole","gates","cell_only","direct")] for s in stats[:5]], flush=True)
    return dict(path=str(path),source=digest(path/"checkpoint_latest.npz"),
                cycle=engine.cycle,population=engine.config.population,goods=engine.config.goods,
                contacts=engine.config.acquaintances,attempts=snap.proposed_trade_count,
                accepted=snap.accepted_trade_count,groups=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints",type=Path,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    _worker_setup(8)
    os.environ.update(EM_LAB_DEPENDENCIES="1",EM_PRICE_LIVE="1",EM_NATIVE_BASKET_SEARCH="optimized")
    result = dict(scope=__doc__, workers=8, priority=priority(), binary=digest(native_binary_path()),
                  signs="link includes all random-link calls with candidate even if already present. "
                        "Peer gates track actual changes, not persistence. Cell-only and direct "
                        "are diagnostic projections, not safe read sets. Weights=max(1, attempts)",
                  panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            result["panels"].append(observe(path))
            _atomic_write_json(args.out,result)


if __name__=="__main__":
    main()
