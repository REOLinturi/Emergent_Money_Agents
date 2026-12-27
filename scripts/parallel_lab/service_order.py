"""Do identical households at an identical opening benefit from going first?

Within each contiguous, directly independent group, compare first-to-last
versus last-to-first service of the same active baskets. The second market
is disposable. Subsequent groups see only the forward results. This is a
stress test of a mechanism, not a simultaneous realisation of both paths.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, _atomic_write_json, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.parallel_lab.phenomena import ARMS, sample
from scripts.parallel_lab.screen import set_variant
from scripts.parallel_lab.workers import state_id
from scripts.price_search_continuity import health

NAMES = ("deals", "stale", "consumption_over_base", "receipts_at_private_bid",
         "rejections", "failed", "time_left_before_leisure")


def contrast(effects):
    table = np.asarray(effects, dtype=float).reshape(-1, 3+2*len(NAMES))
    if (not np.isfinite(table).all() or not len(table)
            or not np.array_equal(table[:, 0], np.arange(len(table)))):
        raise ValueError("Invalid owner observations")
    n, position, size = table[:, :3].astype(int).T
    if (not np.array_equal(table[:, :3], table[:, :3].astype(int))
            or np.any(position < 0) or np.any(position >= size)
            or np.any(n < position) or np.any(n-position+size>len(n))
            or not np.array_equal(size[n-position],size)
            or np.any(position[n-position]!=0)
            or np.any(np.diff(n-position) != (position[1:]==0)*size[:-1])):
        raise ValueError("Noncontiguous group")
    forward, backward = table[:, 3::2], table[:, 4::2]
    single = size == 1
    if not np.array_equal(forward[single], backward[single]):
        raise ValueError("Synthetic difference without competition")
    # Odd middle positions are equally late in both orders. Their actual
    # counterparties may nevertheless have been visited by different buyers.
    earlier, later = 2*position < size-1, 2*position > size-1
    edges = (~single) & ((position==0) | (position==size-1))
    first = np.where(earlier[:, None], forward, backward)
    last = np.where(earlier[:, None], backward, forward)
    result = {}
    for key, keep in (("ordered", earlier|later), ("extremes",edges),
                      ("original_early", earlier), ("original_late",later)):
        result[key] = {"n":int(keep.sum())}
        if not keep.any():
            continue
        x, y = first[keep], last[keep]
        for j, name in enumerate(NAMES):
            diff = x[:,j]-y[:,j]
            result[key][name] = dict(
                early=float(x[:,j].mean()), late=float(y[:,j].mean()), effect=float(diff.mean()),
                higher=int((diff>0.).sum()), lower=int((diff<0.).sum()),
                mean_absolute=float(np.abs(diff).mean()), largest=float(np.abs(diff).max()))
    return dict(n=len(table), single=int(single.sum()), different=int(np.any(forward!=backward,axis=1).sum()),
                **result)


def evaluate(path, width, workers):
    tag = "deskserial"+str(width)
    set_variant(ARMS[tag])
    ref = load_checkpoint(path)
    snap, expected = sample(ref, workers)
    ref_id = state_id(ref,_metrics_payload(snap, ref))
    del ref
    e = load_checkpoint(path)
    os.environ["EM_LAB_CONTRAST"]="1"
    try:
        snap, proof = sample(e, workers)
    finally:
        del os.environ["EM_LAB_CONTRAST"]
    if state_id(e, _metrics_payload(snap,e)) != ref_id or proof != expected:
        raise ValueError("The hypothetical order changed the posted economy")
    health(e)
    effects = np.asarray(e._desk_effects).reshape(-1,17)
    if (effects.shape[0] != e.config.population or
            int(effects[:,3].sum()) != snap.accepted_trade_count):
        raise ValueError("Incomplete owner trace")
    return dict(path=str(path), source=digest(path/"checkpoint_latest.npz"), final=ref_id,
                cycle=e.cycle, width=width, seed=e.config.seed, audit=proof,
                effects=contrast(effects))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--width", type=int, default=8, choices=(2,4,8,12,16,24,32))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out",type=Path, required=True)
    args = parser.parse_args()
    _worker_setup(args.workers)
    os.environ.update(EM_NATIVE_BASKET_SEARCH="optimized", EM_PRICE_LIVE="1")
    if args.out.exists():
        parser.error("Choose a fresh output")
    data = dict(scope=__doc__, script=digest(Path(__file__)), binary=digest(native_binary_path()),
                workers=args.workers, priority=priority(), panels=[])
    with AwakeGuard():
        for path in args.checkpoints:
            row = evaluate(path,args.width,args.workers)
            data["panels"].append(row)
            _atomic_write_json(args.out, data)
            print(row["cycle"], json.dumps(row["effects"]["ordered"].get("consumption_over_base")),
                  flush=True)


if __name__ == "__main__":
    main()
