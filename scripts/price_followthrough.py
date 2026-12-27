"""Retail follow-through after the private update. No decisions use future observations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _metrics_payload, load_checkpoint, _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.mature_capture import as_trades, check_state
from scripts.replay_personal_prices import STARTS, flows, pricing
from scripts.run_price_trials import configuration, ROOT, ARMS, SEEDS

EVENT = np.dtype([("pair", "i4"), ("partner", "i4"), ("incoming", "?")])


def split_events(t, goods):
    """Distinguish a received inventory leg from a direct consumption receipt."""
    a, b, x, y = (t[k] for k in ("actor", "peer", "x", "y"))
    legs = np.zeros((len(a), 4), dtype=EVENT)
    for i, (owner, partner, good, incoming) in enumerate((
        (a, b, x, True), (b, a, y, True), (a, b, y, False), (b, a, x, False)
    )):
        legs[:, i]["pair"] = owner*goods + good
        legs[:, i]["partner"] = partner
        legs[:, i]["incoming"] = incoming
    late = np.zeros(legs.shape, bool)
    late[:, [1, 3]] = (a>b)[:, None]
    include = np.ones(legs.shape, bool)
    include[:, 0] = t["inventory"]
    return legs[include & ~late], legs[include & late]


def relayed(events, shape):
    """Existence of a receipt followed by transfer to another partner, not lot tracing."""
    pairs = int(np.prod(shape))
    received = np.flatnonzero(events["incoming"])
    sent = np.flatnonzero(~events["incoming"])
    code, peer = events["pair"], events["partner"]
    first = np.full(pairs, len(events), int)
    np.minimum.at(first, code[received], received)
    # If our first source was this recipient, we need the first OTHER source.
    source = np.full(pairs, -1, int)
    seen = first < len(events)
    source[seen] = peer[first[seen]]
    other = received[peer[received] != source[code[received]]]
    second = np.full_like(first, len(events))
    np.minimum.at(second, code[other], other)
    any_transfer = np.zeros(pairs, bool)
    any_transfer[code[sent[first[code[sent]] < sent]]] = True
    distinct = np.zeros(pairs, bool)
    src = np.where(peer[sent] == source[code[sent]], second[code[sent]], first[code[sent]])
    distinct[code[sent[src < sent]]] = True
    return any_transfer.reshape(shape), distinct.reshape(shape)


def count_events(points):
    out = Counter()
    for i, now in enumerate(points[:-3]):
        future = points[i+1:i+4]
        nxt = future[0]
        old, new = now["old"], now["end"]
        ever, distinct = relayed(np.concatenate([v["events"] for v in future]), old.shape)
        same = nxt["retail"]
        hit = np.logical_or.reduce([f["sold"] for f in future])
        filled = np.logical_or.reduce([f["stocked"] for f in future])
        if (ever & ~(hit & filled)).any() or (distinct & ~ever).any():
            raise ValueError("A relay without both legs")
        down = nxt["end"] < new*.99999
        below = nxt["end"] <= old*1.00001
        for group in ("scarcity", "learned", "floor_only", "retail"):
            mask = now[group]
            for label, which in (("all", mask), ("rare", mask[:, :8])):
                region = slice(which.shape[1])
                for event, val in {
                    "n": mask, "stayed": same, "down": down, "down_same": down & same,
                    "undone": down & same & below, "up": now["up"], "hiked_again": same & (nxt["end"] > new*1.00001),
                    "sale1": nxt["sold"], "stock1": nxt["stocked"], "sale3": hit,
                    "stock3": filled, "both": hit & filled, "relay": ever, "distinct": distinct,
                    "idle": ~hit & ~filled,
                }.items():
                    out[f"{label}.{group}.{event}"] += int(np.count_nonzero(which & val[:,region]))
    return out


def follow(folder, seed, arm, start):
    rows = (folder/"metrics.jsonl").read_bytes().splitlines()
    e = load_checkpoint(folder/f"state_{start}")
    if e.config != configuration(seed,arm) or e.cycle != start:
        raise ValueError("Source mismatch")
    e._inventory_choice_stride = 1_000_000
    prior, points = None, []
    for _ in range(10):
        s = e.state
        ask = s.sales_price.copy()
        prior_role = s.role.copy()
        elastic = s.market.elastic_need.copy()
        metrics = _metrics_payload(e.step(), e)
        if metrics != json.loads(rows[e.cycle-1]):
            raise ValueError(f"Different step: {folder} {e.cycle}")
        t = as_trades(e)
        if metrics["accepted_trade_count"] != len(t):
            raise ValueError("Incomplete trace")
        early, late = split_events(t,e.config.goods)
        now, after, late_cost = flows(t,s,gross_outflow=e.config.experimental_price_gross_outflow)
        if prior is not None:
            v = pricing(e.config,s,ask,elastic,prior,now,after,late_cost,prior_role)
            points.append({k:v[k] for k in ("scarcity","learned","retail","floor_only","sold","stocked","up")} |
                          dict(old=ask,end=s.sales_price.copy(),events=np.concatenate((carry,early))))
        prior, carry = after, late
    if start==490:
        check_state(e,folder)
    counts = count_events(points)
    audit = json.loads((folder/f"replay_{start}.json").read_bytes())
    if audit["identity"]["source"] != digest(folder/"metrics.jsonl"):
        raise ValueError("Stale payment replay")
    for group in ("scarcity", "learned", "floor_only", "retail"):
        for g in ("all","rare"):
            for name in (["n"] if group=="retail" else ["n","both","idle"]):
                ref = group if name=="n" else f"{group}_{name}"
                if counts[f"{g}.{group}.{name}"] != audit["pricing"][g][ref]:
                    raise ValueError(f"Different price counts {g} {group} {name}")
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=["personal","window","step"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _worker_setup(8)
    report = dict(binary=digest(native_binary_path()), script=digest(Path(__file__)), trials={})
    with AwakeGuard():
        for seed in args.seeds:
            for arm in args.arms:
                name = f"{seed}_{arm}"
                folder = args.root/name
                samples = {}
                for start in STARTS:
                    sample = follow(folder,seed,arm,start)
                    print(name, start, sample["all.scarcity.n"],sample["all.scarcity.distinct"], flush=True)
                    samples[start] = sample
                report["trials"][name] = dict(source=digest(folder/"metrics.jsonl"),samples=samples)
                _atomic_write_json(args.out,report)
