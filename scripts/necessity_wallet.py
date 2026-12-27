"""Separate agent-level scarcity of alternatives from a particular good's signal."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard
from scripts.necessity_forecast import (AGENTS, GOODS, SEEDS, TRACE, TEST, CHECKS, mature,
                                        experience, subset, concat, predictors, fit, evaluate,
                                        validate_external, standardization_configs)


def wallet(d):
    # Compute before pooling paths. Aggregate over the same individual's current free goods.
    _, ids = np.unique(AGENTS*d["cycle"].astype(np.int64) + d["key"]//GOODS, return_inverse=True)
    d["available"] = np.bincount(ids)[ids]
    for k in ("value","paid","count","critical"):
        d["total_"+k] = np.bincount(ids,weights=d[k])[ids]
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    checks = json.loads(CHECKS.read_bytes())
    report = dict(forward={},external={},models={})
    _worker_setup(8)
    with AwakeGuard():
        held, training = {}, []
        for seed in SEEDS:
            panel = wallet(mature(seed, experience(TRACE, seed), checks))
            held[seed] = subset(panel,panel["cycle"]>=TEST)
            training.append(subset(panel,panel["cycle"]<=413))
            del panel
        d = concat(training)
        del training
        y = d["none"][:,None].astype(float)
        models = {}
        for label in ("wallet","wallet_pool","wallet_critical","wallet_pool_critical"):
            reg = models[label] = fit(predictors(d,label),y)
            report["models"][label] = dict(center=reg[0].tolist(), scale=reg[1].tolist(),
                                            beta=reg[2].tolist())
            print("fit",label,flush=True)
        del d, y
        for seed,data in held.items():
            report["forward"][seed] = evaluate(data,models,("none",))
        for name in standardization_configs():
            for day in (46,156,306,496):
                data,_ = validate_external(args.external,name,day)
                report["external"][f"{name}_{day}"] = evaluate(wallet(data),models,("none",))
        args.out.write_text(json.dumps(report,indent=1,allow_nan=False))


if __name__ == "__main__":
    main()
