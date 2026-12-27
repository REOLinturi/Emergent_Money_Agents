"""Local summary of a single finished diagnostic, not a population report."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from scripts import gpu_exchange as g


def check_turn(row, threshold, n):
    tries = g.integer(row["attempts"], threshold, 10000)
    accepted = g.integer(row["accepted"], 0, tries)
    codes = row["codes"]
    g.need(not row["hit_limit"] and row["wallet_verified"] is True and len(codes) == 8
           and sum(g.integer(v) for v in codes) == tries and not codes[6]
           and codes[0] == accepted and codes[7] == row["stale"]
           and sum(codes[1:6]) == row["refusals"], "Unfinished or invalid turn")
    stage = g.integer(row["stage"], 0, 1)
    actor = g.integer(row["actor"], 0, n-1)
    c = Counter(turns=1, attempts=tries, accepted=accepted,
                stale=row["stale"], refusals=row["refusals"])
    if accepted:
        for key in ("owner_negative", "peer_negative"):
            c[key] += g.integer(row[key], 0, accepted)
    if stage:
        b = row["bridges"]
        count = g.integer(b["count"], 0, max(0, accepted-1))
        overlap = g.integer(b["price_overlap"], 0, count)
        other = g.integer(b["prior_other"], 0, count)
        g.integer(b["prior_same"], 0, count-other)
        capacity = g.integer(b["prior_other_capacity"], 0, other)
        both = g.integer(b["prior_other_capacity_overlap"],
                         max(0, capacity+overlap-count), min(capacity, overlap))
        c.update(bridges=count, price_overlap=overlap, prior_other_capacity=capacity,
                 capacity_and_overlap=both, with_capacity=int(capacity > 0),
                 with_bridge=int(count > 0))
    return (stage, actor), c


def summarize(path):
    digest = hashlib.sha256()
    by_group = defaultdict(Counter)
    pending = set()
    seen = high = closed = volume = 0
    peak = Counter()
    end = False
    with path.open("rb") as file:
        header = file.readline()
        g.need(header.endswith(b"\n"), "Incomplete header")
        digest.update(header)
        h = g.parse(header)
        g.need(h["kind"] == "diagnostic" and h["schema"] in (2, 3)
               and h["kernel"] == g.KERNEL and h["observer"] == g.OBSERVER,
               "Expected a dated G60 diagnostic v2 or v3")
        n = g.integer(h["population"], 103, 100000)
        threshold = g.integer(h["threshold"], 1, 10000)
        first = g.integer(h["first"], 1, 3000)
        target = g.integer(h["target"], first, 3000)
        g.need(target-first+1 == h["days"], "Wrong day range")
        g.integer(h["seed"], 0, 2**31-1)
        g.token(h["code"])
        if first > 1:
            g.token(h["predecessor"])
        else:
            g.need(h["predecessor"] is None, "Unexpected predecessor")
        cycle = first
        for line in file:
            g.need(not end and line.endswith(b"\n"), "Extra or incomplete entry")
            digest.update(line)
            row = g.parse(line)
            kind = row["kind"]
            if kind == "done":
                g.need(cycle == target+1 and not pending and row["through"] == target
                       and row["checked"] == seen, "Unexpected diagnostic close")
                end = True
                continue
            g.need(cycle <= target and row["cycle"] == cycle, "Nonconsecutive day")
            if kind == "turn":
                pair, counts = check_turn(row, threshold, n)
                g.need(pair not in pending, "Repeated owner and stage")
                pending.add(pair)
                high = max(high, counts["attempts"])
                closed += counts["accepted"]
                seen += 1
                stage = "inventory" if pair[0] else "direct"
                lo = max(threshold, next(x for x in (1500, 1000, 500, 1) if counts["attempts"] >= x))
                by_group[f"{stage}_{lo}"].update(counts)
                continue
            g.need(kind == "day" and row["checked"] == seen and
                   row["over_threshold"] == len(pending), "Missing inspected turn")
            p = g.integer(row["peak"], 0, 10000)
            g.need((not pending and p < threshold) or (pending and high == p),
                   "Incorrect daily maximum")
            volume += g.integer(row["accepted"], closed)
            if p > peak["attempts"]:
                peak["attempts"], peak["cycle"] = p, cycle
            cycle += 1
            pending.clear()
            high = closed = 0
    g.need(end, "No verified diagnostic close")
    total = Counter()
    for c in by_group.values():
        total.update(c)
    return dict(scope="diagnostic only; bins named by inclusive lower bound",
                source=digest.hexdigest(), population=n, seed=h["seed"], first=first, target=target,
                kernel=h["kernel"], code=h["code"], observer=h["observer"], predecessor=h["predecessor"],
                threshold=threshold, peak=dict(peak), all_accepted=volume,
                bins={k: dict(v) for k, v in sorted(by_group.items())}, selected=dict(total))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", required=True, type=Path, help="Local turns.jsonl")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = summarize(args.turns)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, allow_nan=False, indent=2)
        file.write("\n")
    print(result["selected"])


if __name__ == "__main__":
    main()
