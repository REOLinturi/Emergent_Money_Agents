"""Replay stock quotes offline and evaluate the first reversal in each actor's turn."""
import argparse
from collections import Counter
import copy
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.legacy_cycle import LegacyCycleRunner
from emergent_money.legacy_cycle_native import _load_native_search_module
from emergent_money.long_run import load_checkpoint, _metrics_payload
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .audit_basket_stock import digest, run_optimized
    from .run_stock_comparison import configurations, stock_config
else:
    from audit_basket_stock import digest, run_optimized
    from run_stock_comparison import configurations, stock_config


def reversals(trades):
    """Track only actual exchanges. A third use of either good resets its pair."""
    mate = {}
    seen = {}
    for i, t in enumerate(trades):
        x, slot, y = map(int, t[:3])
        if mate.get(x) != y:
            for good in (x, y):
                if good in mate:
                    old = mate.pop(good)
                    del mate[old]
                    del seen[min(good, old), max(good, old)]
            mate[x], mate[y] = y, x
        history = seen.setdefault((min(x, y), max(x, y)), {})
        prev = history.get(slot)
        if prev is not None and trades[prev][0] == y:
            yield prev, i
        history[slot] = i


def outcome(a, b):
    # First trade: actor gets X, gives Y. Second trade: gets Y, gives X.
    q, r, tx, ty = a[6:]
    p, s, uy, ux = b[6:]
    # Normalize each participant's return to handing back what they received.
    actor = ty*ux/(r*s)
    peer = tx*uy*r*s
    return dict(actor_recovery=actor, peer_recovery=peer,
                actor_delta_xy=[q-p*s/ux, p-q*r/ty],
                peer_delta_xy=[p*s-q/tx, q*r-p/uy],
                actor_received_xy=[q, p], actor_paid_yx=[q*r/ty, p*s/ux])


def classify(s, actor, trades, counts, examples, returns):
    counts["surplus_accepted"] += len(trades)
    counts["surplus_involving_rare"] += sum(min(t[0], t[2]) < 8 for t in trades)
    first = True
    for i, j in reversals(trades):
        counts["direction_changes"] += 1
        counts["changes_involving_rare"] += int(min(trades[j][0], trades[j][2]) < 8)
        counts["back_to_back"] += int(i + 1 == j)
        if not first:
            continue
        first = False
        # All later trades could differ if the first reversal was refused.
        a, b = trades[i], trades[j]
        x, slot, y = map(int, a[:3])
        peer = int(s.friend_id[actor, slot])
        result = outcome(a, b)
        ra, rb = result["actor_recovery"], result["peer_recovery"]
        returns.append((ra, rb))
        tol = 1e-9
        if min(ra, rb) > 1+tol:
            raise AssertionError("Both parties made a friction-adjusted round-trip gain")
        kind = ("actor_gain" if ra > 1+tol else "peer_gain" if rb > 1+tol
                else "both_lose" if max(ra, rb) < 1-tol else "boundary")
        counts[kind] += 1
        counts["first_immediate"] += int(i + 1 == j)
        counts["first_involving_rare"] += int(min(x, y) < 8)
        touched = any(t[0] in (x, y) or t[2] in (x, y) for t in trades[i+1:j])
        counts["same_goods_intervened"] += int(touched)
        rows = np.ix_([actor, peer], [x, y])
        buy, sell = s.purchase_price[rows], s.sales_price[rows]
        role = s.role[rows]
        inverted = buy > sell
        counts["inverted"] += int(inverted.any())
        for code, name in [(10, "consumer"), (11, "merchant"), (12, "producer")]:
            counts[name + "_inverted"] += int((inverted & (role == code)).any())
        for who in ("actor", "peer"):
            dx, dy = result[who + "_delta_xy"]
            if max(dx, dy) <= 0 and min(dx, dy) < 0:
                counts[who + "_actually_lost_without_gain"] += 1
                if i + 1 == j:
                    counts[who + "_immediate_loss_without_gain"] += 1
        if i+1 == j:
            counts["immediate_" + kind] += 1
        if kind not in examples or (i+1 == j and not examples[kind]["immediate"]):
            examples[kind] = dict(actor=actor, peer=peer, goods=[x, y], immediate=i+1 == j,
                                  first=a, reverse=b, buy=buy.tolist(), sell=sell.tolist(),
                                  roles=role.tolist(), **result)


def scan(engine):
    runner = LegacyCycleRunner(engine)
    runner._reset_cycle_state()
    native = _load_native_search_module()
    s, c = engine.state, engine.config
    counts, examples, returns = Counter(), {}, []
    for actor in range(c.population):
        run_optimized(engine, [(actor, phase) for phase in range(3)])
        trace = []
        limit = c.goods * c.acquaintances
        proposed, done, *_ = native.run_phenomenon_session_stage(
            runner, 1, np.array([actor], np.int32), limit, trace=trace)
        trades = [t for t in trace if t[3] == 0]
        if proposed != len(trace) or len(trades) != done:
            raise RuntimeError("Incomplete trace")
        counts["capped"] += int(proposed == limit)
        classify(s, actor, trades, counts, examples, returns)
        run_optimized(engine, [(actor, 4)])
    if c.experimental_no_roundtrip and returns:
        raise AssertionError("Forbidden reverse trade executed")
    if counts["inverted"] != len(returns):
        print("Check low-price or tied directions:", len(returns)-counts["inverted"])
    return dict(counts=dict(counts), actors_with_reversal=len(returns),
                recovery_p10_p50_p90=(np.percentile(returns, [10, 50, 90], axis=0).tolist()
                                     if returns else []),
                stock_hash=digest(s.stock), examples=examples)


def compare(engine, root):
    result = {}
    # No runs or checkpoints are written: branch for one cycle in memory only.
    for guard in (False, True):
        cfg = replace(engine.config, experimental_no_roundtrip=guard)
        trial = SimulationEngine(cfg, engine.backend, copy.deepcopy(engine.state))
        trial.cycle = engine.cycle
        audit = scan(trial)
        trial = SimulationEngine(cfg, engine.backend, copy.deepcopy(engine.state))
        trial.cycle = engine.cycle
        payload = _metrics_payload(trial.step(), trial)
        if digest(trial.state.stock) != audit["stock_hash"]:
            raise AssertionError("Trace does not reproduce the optimized stock balances")
        if not guard:
            rows = (root / "wide" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if trial.cycle <= len(rows):
                recorded = json.loads(rows[trial.cycle-1])
                if recorded != payload:
                    raise AssertionError([k for k in recorded if recorded[k] != payload[k]])
                audit["matches_recorded_metrics"] = True
        result["guard_on" if guard else "guard_off"] = dict(**audit, metrics=payload)
        del trial
    return result


def main(args):
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    manifest = json.loads((args.root / "comparison.json").read_text(encoding="utf-8"))
    cfg = configurations(manifest["configs"]["wide"]["seed"])["wide"]
    sha = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    if asdict(cfg) != stock_config(manifest["configs"]["wide"]) or sha != manifest["native_sha256"]:
        raise ValueError("Select the original isolated build and experiment")
    engine = load_checkpoint(args.checkpoint) if args.checkpoint else SimulationEngine.create(cfg)
    if engine.config != cfg:
        raise ValueError("Expected the wide arm")
    report = dict(native_sha256=sha, source=str(args.root), cycles={})
    for cycle in sorted(set(args.cycles)):
        if cycle <= engine.cycle:
            raise ValueError("Source must precede the requested cycle")
        while engine.cycle < cycle-1:
            engine.step()
        result = compare(engine, args.root)
        report["cycles"][cycle] = result
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(cycle, result["guard_off"]["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cycles", nargs="+", type=int)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    with AwakeGuard():
        main(args)
