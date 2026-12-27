"""Within-intermediary independence benchmark for the countergoods of a relay."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .analyze_inventory_diversity import FIRST, LAST, AGENTS, GOODS
else:
    from analyze_inventory_diversity import FIRST, LAST, AGENTS, GOODS


def independent(r, block):
    """Preserve both local quantity-weighted marginals, not the pairing."""
    ids = r["g"].astype(np.int32)*AGENTS + r["b"]
    _, group = np.unique(ids*32 + (r["cycle"]-FIRST)//block, return_inverse=True)
    total = np.bincount(group, r["q"])
    paid, obtained = r["paid"], r["obtained"]
    side = (np.arange(GOODS)+1)**2
    far = np.maximum.outer(side, side) >= 10*np.minimum.outer(side, side)
    p = np.bincount(group*GOODS+obtained, r["q"], minlength=len(total)*GOODS).reshape(-1, GOODS)
    p /= total[:, None]
    return {"far": far[paid, obtained], "expected_far": (p @ far.T)[group, paid],
            "same": paid == obtained, "expected_same": p[group, paid]}


def benchmark(r, block):
    fields = independent(r, block)
    result = {}
    groups = {"rare": range(8), "common": range(8, GOODS), **{f"g{i}": [i] for i in range(GOODS)}}
    q = np.bincount(r["g"], r["q"])
    for key, x in fields.items():
        amount = np.bincount(r["g"], x*r["q"])
        for name, ids in groups.items():
            result.setdefault(name, {})[key] = float(amount[ids].sum()/q[ids].sum())
    return result


def report(root, summary, output):
    ref = json.loads(summary.read_text())
    if ref["traces"] != json.loads((root / "traces.json").read_text()):
        raise ValueError("Wrong trace")
    out = dict(traces=ref["traces"], cohorts=[FIRST, LAST], arms={})
    for arm in ref["traces"]:
        for book in ("fifo", "lifo"):
            name = arm+"_"+book
            print(name, flush=True)
            data = np.concatenate([np.load(root / arm / book / f"{n}.npy", mmap_mode="r")
                                   for n in range(FIRST, LAST+1)])
            result = out["arms"][name] = {}
            for block in (8, LAST-FIRST+1):
                result[block] = benchmark(data, block)
                for key in ("rare", "common", "g0"):
                    prev = ref["arms"][name]["by_good" if key == "g0" else "raw"][key]
                    np.testing.assert_allclose(result[block][key]["far"], prev["need_ratio10"], atol=1e-10)
    output.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report(args.root, args.summary, args.output)
