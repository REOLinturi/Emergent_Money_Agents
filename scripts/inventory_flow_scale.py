"""Separate current net flows, decayed turnover and the moving need denominator."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(trace, pairs, report):
    out = {}
    for root in (pairs, trace):
        if json.loads((root / "experiment.json").read_text()) != report["experiment"]:
            raise ValueError("Wrong experiment")
    for name, result in report["arms"].items():
        out[name] = {}
        for n in (20, 30, 40, 50):
            goods = json.loads((pairs / name / f"goods_{n}.json").read_text())
            if [r["id"] for r in goods if r["rare"]] != list(range(8)):
                raise ValueError("Unexpected group")
            with np.load(trace / name / f"{n}.npz") as data:
                stock = data["closing"].sum(axis=0)[:8]
                trades = data["trades"]
            net = sum(float(trades[k + "_net"][trades[k] < 8].sum()) for k in ("x", "y"))
            np.testing.assert_allclose(net, result["daily"][str(n)]["rare"]["net"], rtol=1e-10)
            # relative_stock and relative_trade_flow use the same effective needs.
            if np.any(stock <= 0):
                raise ValueError("Cannot infer needs from empty inventory")
            need = stock / np.array([g["stock"] for g in goods[:8]])
            flow = np.array([g["flow"] for g in goods[:8]])
            out[name][n] = dict(net=net, stock=float(stock.sum()), need=float(need.sum()),
                recent_flow=float(flow @ need), pooled_ratio=float((flow @ need)/need.sum()),
                mean_ratio=float(flow.mean()), score_share=sum(g["media"] for g in goods[:8])
                / sum(g["media"] for g in goods))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "pairs", "report", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare(args.trace, args.pairs, json.loads(args.report.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
