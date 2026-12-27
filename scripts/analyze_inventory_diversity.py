"""Compare local breadth and consumption vs. onward circulation, offline only."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.engine import SimulationEngine
from emergent_money.long_run import _metrics_payload
from emergent_money.power_guard import AwakeGuard

if __package__:
    from .trace_inventory_diversity import FATES, START, END, HORIZON
    from .run_inventory_pairs import research_config, stock_config
else:
    from trace_inventory_diversity import FATES, START, END, HORIZON
    from run_inventory_pairs import research_config, stock_config


FIRST = START + 5
LAST = END - HORIZON
AGENTS = 3000
GOODS = 30
GROUPS = AGENTS * GOODS


def inclusion(count, total, k):
    """Probability that at least one of count tickets appears in k draws without replacement."""
    missing = np.ones_like(count, dtype=float)
    for i in range(k):
        missing *= np.maximum(0, total-count-i) / np.maximum(1, total-i)
    return 1.-missing


def endpoint(groups, values, n, k):
    # Both peer ids and good ids fit within the radix AGENTS.
    key, count = np.unique(groups.astype(np.int64)*AGENTS + values, return_counts=True)
    index = key // AGENTS
    p = inclusion(count, n[index], k)
    return key, p, np.bincount(index, p, minlength=GROUPS)


def breadth(rows, k):
    """Expected variety of k distinct incoming and k outgoing legs for each B,g."""
    ids = rows["g"].astype(np.int32)*AGENTS + rows["b"]
    left = np.unique(rows["in_id"], return_index=True)[1]
    right = np.unique(rows["out_id"], return_index=True)[1]
    inputs, outputs = ids[left], ids[right]
    ni = np.bincount(inputs, minlength=GROUPS)
    no = np.bincount(outputs, minlength=GROUPS)
    valid = (ni >= k) & (no >= k)
    stats = {}
    for kind, a, b in (("peer", "a", "c"), ("good", "paid", "obtained")):
        x, px, stats[kind+"_in"] = endpoint(inputs, rows[a][left], ni, k)
        y, py, stats[kind+"_out"] = endpoint(outputs, rows[b][right], no, k)
        both, i, j = np.intersect1d(x, y, assume_unique=True, return_indices=True)
        stats[kind+"_both"] = np.bincount(both // AGENTS, px[i]*py[j], minlength=GROUPS)
    return valid, stats, np.bincount(ids, rows["q"], minlength=GROUPS)


def breadth_summary(b, lo, hi):
    valid, stats, volume = b
    part = slice(lo*AGENTS, hi*AGENTS)
    ok = valid[part]
    out = dict(eligible=int(ok.sum()), active=int((volume[part] > 0).sum()),
               coverage=float(volume[part][ok].sum()/volume[part].sum()))
    if ok.any():
        out.update({key: float(values[part][ok].mean()) for key, values in stats.items()})
    return out


def outcomes(r):
    # Fractions reflect physical quantities at each destination, not price or value.
    changed = r["paid"] != r["obtained"]
    small = np.minimum(r["paid"], r["obtained"]).astype(float) + 1
    large = np.maximum(r["paid"], r["obtained"]).astype(float) + 1
    fields = {k: r[k] for k in FATES + ("direct", "merchant", "c_merchant", "to_stock", "bridge", "changed")}
    fields.update(new_good=changed, cross_turn=~r["same_turn"], held=1.-sum(r[k] for k in FATES),
                  new_and_cross=changed & ~r["same_turn"],
                  need_ratio10=(large/small)**2 >= 10)
    return fields


def weighted(fields, weights):
    s = weights.sum()
    if not s:
        raise ValueError("Empty comparison")
    return {key: float((a*weights).sum()/s) for key, a in fields.items()}


def balance(groups, first, second):
    """Overlap weighting: identical stratum mix, no extrapolation onto unmatched cells."""
    _, ix = np.unique(groups, return_inverse=True)
    shares = []
    for w in (first, second):
        shares.append(np.bincount(ix, w) / w.sum())
    overlap = np.minimum(*shares)
    weights = []
    for w, s in zip((first, second), shares):
        factor = np.divide(overlap, s, out=np.zeros_like(s), where=s > 0.)
        weights.append(w * factor[ix])
    return float(overlap.sum()), weights


def strata(r, relative=False, roles=False, need=None, resolution=1):
    # Match the entire B->C delivery, not a smaller traced contribution to it.
    size = r["lot"]
    if relative:
        size = size / (1. + r["g"])**2
    if need is not None:
        size = size / need
    week = (r["cycle"].astype(np.int32)-FIRST)//8
    group = (week*32 + r["age"])*2 + r["same_turn"]
    if roles:
        group = (group*2 + r["merchant"])*2 + r["c_merchant"]
    return group*4096 + np.floor(np.log2(size)*resolution).astype(np.int32)


def compare(r, fields, **options):
    rare = r["g"] < 8
    overlap, weights = balance(strata(r, **options), r["q"]*rare, r["q"]*~rare)
    return dict(overlap=overlap, rare=weighted(fields, weights[0]), common=weighted(fields, weights[1]))


def forward_check(r):
    """Measure B's breadth before the test period; match consumed vs forwarded units of the same good."""
    split = 37
    cut = np.searchsorted(r["cycle"], split)
    valid, stats, _ = breadth(r[:cut], 5)
    later = r[cut:]
    group = later["g"].astype(np.int32)*AGENTS + later["b"]
    ok = valid[group]
    x = later[ok]
    fields = {k: v[group[ok]] for k, v in stats.items()}
    result = dict(relative=compare(x, fields, relative=True), physical=compare(x, fields))
    for label, side in (("rare", later["g"] < 8), ("common", later["g"] >= 8)):
        mask = valid[group] & side
        x = later[mask]
        fields = {k: v[group[mask]] for k, v in stats.items()}
        fields["new_good"] = x["paid"] != x["obtained"]
        cells = strata(x).astype(np.int64)*GOODS + x["g"]
        use, relay = x["q"]*x["use"], x["q"]*x["onward"]
        overlap, weights = balance(cells, use, relay)
        result[label] = dict(coverage=float(x["q"].sum()/later["q"][side].sum()),
                             overlap=overlap, consumed=weighted(fields, weights[0]),
                             onward=weighted(fields, weights[1]))
    return result


def summaries(r, fields, code, names):
    q = r["q"]
    volume = np.bincount(code, q, minlength=len(names))
    out = {name: dict(volume=float(value)) for name, value in zip(names, volume)}
    for key, values in fields.items():
        means = np.bincount(code, q*values, minlength=len(names)) / volume
        for name, value in zip(names, means):
            out[name][key] = float(value)
    return out


def delivery_need(r, actor, old, updated, elastic):
    # Each agent updates its level during preparation, before its own turn's trades.
    # The market basket changes only at the end of the cycle.
    n, c, g = r["cycle"], r["c"], r["g"]
    level = np.where(c <= actor, updated[n, c], old[n, c])
    return (1. + g)**2 + np.maximum(level-1., 0.) * elastic[n, g]


def replay_needs(arm, pairs, trace, digest):
    cfg = research_config(int(arm.split("_")[0]))
    manifest = json.loads((trace / "experiment.json").read_text())
    if (stock_config(manifest["configs"][arm]) != asdict(cfg) or manifest["native_sha256"] !=
            hashlib.sha256(native_binary_path().read_bytes()).hexdigest()):
        raise ValueError("Wrong configuration or research build")
    history = (pairs / arm / "metrics.jsonl").read_text().splitlines()
    engine = SimulationEngine.create(config=cfg)
    s = engine.state
    old = np.zeros((END+1, AGENTS))
    updated = np.zeros_like(old)
    elastic = np.zeros((END+1, GOODS))
    actors = []
    checksum = hashlib.sha256()
    for n in range(1, END+1):
        old[n], elastic[n] = s.needs_level, s.market.elastic_need
        if _metrics_payload(engine.step(), engine) != json.loads(history[n-1]):
            raise AssertionError((arm, n, "Metrics differ"))
        updated[n] = s.needs_level
        if n >= START:
            path = trace / arm / f"{n}.npz"
            checksum.update(hashlib.sha256(path.read_bytes()).digest())
            with np.load(path) as data:
                np.testing.assert_array_equal(s.stock, data["closing"])
                actors.append(data["trades"]["actor"].copy())
    if checksum.hexdigest() != digest:
        raise ValueError("Wrong flow trace")
    return np.concatenate(actors), old, updated, elastic


def analyze(folder, replay):
    rows = np.concatenate([np.load(folder / f"{n}.npy", mmap_mode="r") for n in range(FIRST, LAST+1)])
    fields = outcomes(rows)
    actors, old, updated, elastic = replay
    actor = actors[(rows["out_id"]-1)//2]
    need = delivery_need(rows, actor, old, updated, elastic)
    goods = [f"g{i}" for i in range(GOODS)]
    groups = ["rare", "common"]
    out = dict(fragments=len(rows),
               by_good=summaries(rows, fields, rows["g"], goods),
               raw=summaries(rows, fields, (rows["g"] >= 8).astype(int), groups),
               periods=summaries(rows, fields, ((rows["cycle"]-FIRST)//8)*2 + (rows["g"] >= 8),
                                 [f"{i}-{min(LAST,i+7)}_{g}" for i in range(FIRST,LAST+1,8) for g in groups]))
    for name, opts in (("physical", {}), ("relative", {"relative": True}),
                       ("relative_roles", {"relative": True, "roles": True}),
                       ("effective", {"need": need}),
                       ("effective_roles", {"need": need, "roles": True}),
                       ("effective_fine", {"need": need, "resolution": 4})):
        out[name] = compare(rows, fields, **opts)
    out["size"] = {}
    for key, keep in (("rare", rows["g"] < 8), ("common", rows["g"] >= 8)):
        w = rows["q"][keep]
        out["size"][key] = weighted({"over_need": rows["lot"][keep] > need[keep],
                                     "over_3_need": rows["lot"][keep] > 3*need[keep]}, w)
    out["forward_check"] = forward_check(rows)
    for k in (3, 5):
        b = breadth(rows, k)
        for key, lo, hi in [("rare", 0, 8), ("common", 8, 30)]:
            out["raw"][key][f"breadth{k}"] = breadth_summary(b, lo, hi)
        for g, label in enumerate(goods):
            out["by_good"][label][f"breadth{k}"] = breadth_summary(b, g, g+1)
    return out


def report(root, trace, pairs, path):
    traces = json.loads((root / "traces.json").read_text(encoding="utf-8"))
    results = dict(traces=traces, cohorts=[FIRST, LAST], follow_through=HORIZON, arms={})
    for arm in traces:
        replay = replay_needs(arm, pairs, trace, traces[arm])
        for key in ("fifo", "lifo"):
            print(arm, key, flush=True)
            results["arms"][arm+"_"+key] = analyze(root / arm / key, replay)
    path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        report(args.root, args.trace, args.pairs, args.output)
