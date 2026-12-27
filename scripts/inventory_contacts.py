"""Did the endpoints of later relays already trade or share other observed partners?"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .analyze_inventory_diversity import AGENTS, START, END, LAST, weighted
else:
    from analyze_inventory_diversity import AGENTS, START, END, LAST, weighted


SPLIT = 37


def connections(r, edges):
    a, b, c = r["a"], r["b"], r["c"]
    # A and C can have B in common by construction. Exclude that path.
    graph = edges.astype(np.float32)
    shared = (graph @ graph.T)[a, c] - (edges[a, b] & edges[b, c])
    direct = edges[a, c]
    degree = edges.sum(axis=1)
    da = degree[a] - edges[a, b] - direct
    dc = degree[c] - edges[b, c] - direct
    return dict(direct=direct, shared=shared, isolated=(shared == 0) & ~direct,
                both_active=(da > 0) & (dc > 0),
                jaccard=shared / np.maximum(1, da+dc-shared))


def report(root, trace, output):
    traces = json.loads((root / "traces.json").read_text())
    result = dict(traces=traces, previous=[START, SPLIT-1], cohorts=[SPLIT, LAST], arms={})
    for arm, digest in traces.items():
        edges = np.zeros((AGENTS, AGENTS), dtype=bool)
        checksum = hashlib.sha256()
        for n in range(START, END+1):
            path = trace / arm / f"{n}.npz"
            checksum.update(hashlib.sha256(path.read_bytes()).digest())
            if n < SPLIT:
                with np.load(path) as data:
                    t = data["trades"]
                    edges[t["actor"], t["peer"]] = True
                    edges[t["peer"], t["actor"]] = True
        if digest != checksum.hexdigest():
            raise ValueError("Wrong trace")
        for key in ("fifo", "lifo"):
            r = np.concatenate([np.load(root / arm / key / f"{n}.npy", mmap_mode="r")
                                for n in range(SPLIT, LAST+1)])
            # Keep both hops strictly after the contact-history cutoff.
            r = r[r["cycle"] - r["age"] >= SPLIT]
            fields = connections(r, edges)
            out = result["arms"][arm+"_"+key] = {}
            for name, mask in (("g0", r["g"] == 0), ("rare", r["g"] < 8), ("common", r["g"] >= 8)):
                q = r["q"] * mask
                out[name] = dict(volume=float(q.sum()), all=weighted(fields, q),
                                 consumed=weighted(fields, q*r["use"]),
                                 onward=weighted(fields, q*r["onward"]))
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report(args.root, args.trace, args.output)
