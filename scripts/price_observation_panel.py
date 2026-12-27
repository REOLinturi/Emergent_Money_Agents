"""Aggregate four matched private-observation traces, keeping seed-level contrasts."""
from collections import Counter
import json
from pathlib import Path

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_observation_audit import STARTS
from scripts.price_policy_panel import TRIALS, SEEDS, STANDARDIZATION_SEEDS, ROOT, ADDITIONAL

SEED_ORDER = (*SEEDS, *STANDARDIZATION_SEEDS)
ARMS = ("window", "ledger", "delivery", "single", "simple")


def measures(c):
    summary = {}
    for kind in ("all", "then", "close"):
        for field in ("inflow", "acquisitions"):
            summary[kind+"_"+field] = c[kind+"_rare_"+field]/c[kind+"_"+field]
    for group in ("rare", "other"):
        for field in ("closed", "higher", "lower"):
            for prefix in ("", "_value"):
                key = group+"_"+field+prefix
                summary[key] = c[key]/c[group+"_payments"+prefix]
        n = c[group+"_higher"]
        summary[group+"_closed_if_higher"] = c[group+"_closed"]/n if n else None
    return summary


def collect():
    sources = {}
    trials = {}
    for root, tag, seeds in ((ROOT, "", SEEDS), (ADDITIONAL, "confirm_", STANDARDIZATION_SEEDS)):
        for suffix, arms in (("", ARMS[:-1]), ("simple_", ARMS[-1:])):
            path = TRIALS/f"price_{tag}{suffix}observations.json"
            raw = json.loads(path.read_bytes())
            # Earlier audit is identical for these arms, which do not enable
            # complete-price accounting. Do not mix it into a retail run.
            legacy = "4cdbc510afbba98ae2b34e8f9ee390d08814b62c8f1905aebec36dbdda3bb549"
            if (raw["script"] not in (digest(Path(__file__).with_name("price_observation_audit.py")),legacy)
                    or set(raw["trials"]) != {f"{s}_{a}" for s in seeds for a in arms}):
                raise ValueError(f"Different experiment: {path}")
            sources[path.name] = digest(path)
            for name, row in raw["trials"].items():
                folder = root/name
                if row["source"] != digest(folder/"metrics.jsonl"):
                    raise ValueError(f"Changed journal: {folder}")
                journal = [json.loads(v) for v in (folder/"prices.jsonl").read_bytes().splitlines()]
                totals = Counter()
                for start in STARTS:
                    c = Counter(row["samples"][str(start)])
                    # The first period supplies the price alternative for the next one.
                    if (c["trades"] != sum(v["trades"] for v in journal[start:start+10])
                            or c["rare_payments"]+c["other_payments"] !=
                            sum(v["consume"] for v in journal[start+1:start+10])
                            or c["rare_payments"] != sum(v["rare_consume"] for v in journal[start+1:start+10])):
                        raise ValueError(f"Unmatched transactions: {name}, {start}")
                    totals.update(c)
                if totals != Counter(row["totals"]):
                    raise ValueError(f"Changed totals: {name}")
                trials[name] = totals
    return sources, trials


def aggregate(trials):
    report = {}
    for arm in ARMS:
        counts = [trials[f"{s}_{arm}"] for s in SEED_ORDER]
        combined = sum(counts, Counter())
        rates = [measures(c) for c in counts]
        report[arm] = dict(totals=combined, pooled=measures(combined),
                           seeds={k:[r[k] for r in rates] for k in rates[0]})
    for a,b in (("window","single"), ("delivery","simple"), ("window","delivery"),
                ("window","simple"), ("ledger","delivery")):
        x = report[a]["seeds"]
        y = report[b]["seeds"]
        report[b+"_minus_"+a] = {
            k:[v-u if u is not None and v is not None else None for u,v in zip(x[k],y[k])] for k in x
        }
    return report


if __name__ == "__main__":
    sources, trials = collect()
    payload = dict(seeds=SEED_ORDER, starts=STARTS, sources=sources,
                   receipt_periods="+1..10", payment_periods="+2..10", results=aggregate(trials))
    _atomic_write_json(TRIALS/"price_observation_panel.json",payload)
