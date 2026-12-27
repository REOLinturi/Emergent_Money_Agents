"""Passive dashboard observations. No simulation or native audit runs in HTTP requests."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .dto import GoodSnapshot


def circulation(goods: list[GoodSnapshot]) -> dict:
    total = sum(g.circulation_score for g in goods)
    return {
        "rare_share": sum(g.circulation_score for g in goods if g.is_rare)/total if total else None,
        "leaders": [g.good_id for g in sorted(goods, key=lambda g: (-g.circulation_score, g.good_id))
                    if g.circulation_score > 0][:5],
    }


def _values(row, key, size):
    values = row[key]
    if not isinstance(values, list) or len(values) != size:
        raise ValueError("Wrong number of goods")
    for x in values:
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
            raise ValueError("Invalid measurement")
        if key not in ("work", "outlay", "increment") and type(x) is not int:
            raise ValueError("Expected integer count")
    return values


def validate_windows(windows, size, last, population=None):
    if not isinstance(windows, list) or not windows:
        raise ValueError("No payment observations")
    previous = 0
    for w in windows:
        if not (type(w["start"]) is int and type(w["end"]) is int
                and previous < w["start"] <= w["end"] <= last):
            raise ValueError("Overlapping or invalid windows")
        previous = w["end"]
        fields = [_values(w, k, size) for k in ("n", "unique", "recent_unique", "work")]
        for n, unique, recent, work in zip(*fields):
            if not (recent <= unique <= n) or (not n and work):
                raise ValueError("Invalid payment totals")
        if "purchase" in w:
            p = w["purchase"]
            if type(p["cycle"]) is not int or not w["start"] <= p["cycle"] <= w["end"]-3:
                raise ValueError("Missing follow-up")
            fields = [_values(p, k, size) for k in ("eligible", "extra", "strict", "spent", "essential")]
            for eligible, extra, strict, spent, essential in zip(*fields):
                if not (essential <= spent <= extra <= eligible and strict <= extra):
                    raise ValueError("Invalid purchase totals")
            if "outlay" in p or "increment" in p:
                costs = _values(p, "outlay", size)
                added = _values(p, "increment", size)
                for cost, delta, n, extra in zip(costs, added, p["eligible"], p["extra"]):
                    if delta > cost or (cost and not n) or (delta and not extra):
                        raise ValueError("Invalid purchase outlay")
            if "people" in p:
                if not isinstance(p["people"], dict) or not population:
                    raise ValueError("Missing buyer population")
                for row in p["people"].values():
                    counts = [row[k] for k in ("before", "extra", "strict")]
                    if not all(type(x) is int for x in counts) or not (
                            population >= counts[0] >= counts[1] >= counts[2] >= 0):
                        raise ValueError("Invalid buyer counts")


class LiquidityArchive:
    """Bind the audit to its exact log prefix, including after a run is extended."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.signature = None
        self.data = {}

    def read(self, config, cycle):
        path = self.folder/"payment_audit.json"
        if not path.is_file() or not config:
            self.signature = None
            return {"windows": []}
        try:
            log = self.folder/"metrics.jsonl"
            signature = (path.stat().st_mtime_ns, log.stat().st_mtime_ns, config, cycle)
            if signature == self.signature:
                return self.data
            obj = json.loads(path.read_bytes())
            if (obj["version"] != 1 or obj["config"] != config or not 0 < obj["cycle"] <= cycle
                    or obj["bytes"] > log.stat().st_size or obj["bytes"] <= 0):
                raise ValueError("Different simulation")
            with log.open("rb") as stream:
                prefix = stream.read(obj["bytes"])
            if hashlib.sha256(prefix).hexdigest() != obj["sha256"]:
                raise ValueError("Different log")
            validate_windows(obj["windows"], config["goods"], obj["cycle"], config.get("population"))
            self.data = {"windows": obj["windows"]}
            self.signature = signature
            return self.data
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            return {"windows": [], "error": "Payment audit incomplete or inconsistent with this run."}
