"""Cross-check matched-state timing series against separately recorded decisions."""
import argparse
import json
from pathlib import Path
from statistics import median

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.audit_price_search import FIELDS
from scripts.price_search_factorial import COMPARISONS, NAMES, order, summarize


def key(panel):
    c = panel["config"]
    shape = tuple(c[k] for k in ("population", "goods", "acquaintances", "active_acquaintances"))
    if shape != (10000, 100, 100, 100) or not c["experimental_personal_prices"]:
        raise ValueError("Unexpected configuration")
    return (c["seed"], c["experimental_surplus_rule"], panel.get("step") or panel["start"]+1)


def trace(panel):
    if panel.get("cold_prices", False) or len(panel["cycles"]) != 1:
        raise ValueError("Need one step from a mature state")
    row, = panel["cycles"]
    counts = row["reasons"]
    if (not row["match"] or not row["live"] or row["prep"] != [False, 0]
            or (row["arrays"], row["metrics"], row["counters"]) != (71, 78, 9)
            or row["cycle"] != panel["start"]+1 or len(row["trace_sha256"]) != 64
            or set(counts) != {"consumption", "inventory"}
            or sum(v["accepted"] for v in counts.values()) != row["accepted"]
            or sum(sum(v.values()) for v in counts.values()) != row["attempts"]
            or not 0 < row["accepted"] <= row["attempts"]):
        raise ValueError("Invalid decision audit")
    return row


def join(timed, audited):
    results = timed["equality"]
    row = trace(audited)
    if (key(timed) != key(audited) or timed["config"] != audited["config"]
            or Path(timed["path"]) != Path(audited["path"])
            or timed["state_sha256"] != audited["source_sha256"]
            or not all(results[k] for k in ("control_live", "live", "equal"))
            or (results["arrays"], results["counters"], results["fields"]) != (71, 9, 78)
            or row["accepted"] != results["trades"] or results["prep_overlap"]["enabled"]
            or len(timed["trials"]) != 8 or timed["warmup"]["order"] != order(-1)):
        raise ValueError("Decision and timing panels do not describe the same step")
    recomputed = summarize(timed["trials"])
    if any(v != timed[k] for k, v in recomputed.items()):
        raise ValueError("Unreproducible timing contrasts")
    seed, rule, step = key(timed)
    return dict(seed=seed, rule=rule, step=step, checkpoint=timed["state_sha256"],
                attempts=row["attempts"], accepted=row["accepted"], trace=row["trace_sha256"],
                **recomputed)


def aggregate(panels):
    if not panels or len(set(p["checkpoint"] for p in panels)) != len(panels):
        raise ValueError("Empty or repeated checkpoints")
    out = {}
    for a, b in COMPARISONS:
        name = f"{a}_to_{b}"
        entries = [p["contrasts"][name] for p in panels]
        ratios = [r["ratio"] for r in entries]
        out[name] = dict(low=min(ratios), median=median(ratios), high=max(ratios),
                         wins=sum(r["wins"] for r in entries), pairs=8*len(panels),
                         passed=sum(int(r["screen"]) for r in entries))
    return dict(steps=len(panels), attempts=sum(p["attempts"] for p in panels),
                accepted=sum(p["accepted"] for p in panels), contrasts=out)


def run(root):
    sources = {}
    def load(stem):
        f = root/f"price_{stem}.json"
        sources[f.name] = digest(f)
        return json.loads(f.read_bytes())

    screen = load("search_screen")
    ids = {k: screen["tests"][k]["binary"] for k in NAMES[1:]}
    ids["buffer"] = screen["control"]
    if len(set(ids.values())) != 4:
        raise ValueError("Expected distinct binaries")
    audits = {}
    for suffix in ("hot", "100_2129", "100_2131"):
        audit = load("audit_combo_"+suffix)
        if (audit["fields"] != list(FIELDS) or audit["native"] != ids["combo"]
                or (audit["priority"], audit["workers"]) != (64, 8)):
            raise ValueError("Different audit conditions")
        for p in audit["panels"]:
            k = key(p)
            if k in audits:
                raise ValueError("Duplicate audit")
            audits[k] = p

    folder = Path(__file__).parent
    controls = [folder/k for k in ("price_search_factorial.py", "benchmark_basket_production.py",
                                    "benchmark_price_search.py")]
    controls += [folder.parent/"src/emergent_money/legacy_cycle.py", root/"price_search_screen.json"]
    expected = {p.name: digest(p) for p in controls}
    panels = []
    for suffix, seed, endpoint in (("", 2129, 250), ("_b", 2131, 500)):
        s = load("search_factorial"+suffix)
        if ((s["priority"], s["workers"], s["repeats"]) != (64, 8, 8)
                or s["sources"] != expected or ids != s["binaries"]
                or [key(p) for p in s["panels"]] != [(2039, "legacy", endpoint+1),
                                                      (seed, "buffer", 451), (seed, "stocked", 451)]):
            raise ValueError("Missing or incompatible timing series")
        material = load(f"target_material_{endpoint}")
        mate, = [p for p in material["panels"] if p["start"] == endpoint]
        if (material["native"] != ids["buffer"] or material["fields"] != list(FIELDS)
                or trace(mate) != trace(audits[key(mate)])):
            raise ValueError("Different full-search results for the same retail economy")
        for index, p in enumerate(s["panels"]):
            if index == 0:
                join(p, mate)
            panel = join(p, audits[key(p)])
            if digest(Path(p["path"])/"checkpoint_latest.npz") != p["state_sha256"]:
                raise ValueError("Original checkpoint changed")
            panels.append(panel)
    data = dict(inputs=sources, script=digest(Path(__file__)), binaries=ids,
                summary=aggregate(panels), states=panels)
    _atomic_write_json(root/"price_search_checks.json", data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiment_results"))
    print(run(parser.parse_args().results)["summary"])
