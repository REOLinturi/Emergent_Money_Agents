"""Audit serial continuity or time paired replays without installing extensions.

The two engines share only their initial data. No observed decision feeds the next step.
"""
import argparse
from contextlib import ExitStack
from dataclasses import fields, is_dataclass
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
from unittest.mock import patch

import numpy as np

from emergent_money.agent_wave_probe import (COUNTERS, _worker_setup, array_fields,
                                              health_checks, native_binary_path)
from emergent_money.long_run import _atomic_write_json, _metrics_payload, load_checkpoint, save_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.audit_price_search import FIELDS, assert_decisions, step
from scripts.benchmark_price_search import check_live, priority, read_control
from scripts.mature_capture import as_trades
from scripts.measure_price_cycles import verify_checkpoint
from scripts.observe_price_chains import history
from scripts.price_sourcing_scale import verified
from scripts.run_price_trials import decision_hashes

FIRST = 451
LAST = 500
MID = 475
CASES = {"retail": (2039, "legacy"), "buffer-hold": (2129, "buffer"), "stocked-hold": (2131, "stocked")}
NAMES = ("buffer", "combo")
MODULES = ("legacy_cycle_native", "legacy_search_backend")
CLOCKS = ("step", "report", "write", "total")
METHODS = ("price_search_checks.py", "measure_price_cycles.py", "audit_price_search.py",
           "benchmark_price_search.py", "run_price_trials.py", "observe_price_chains.py",
           "mature_capture.py", Path(__file__).name)


def credentials(root, tmp):
    record = root/"price_search_checks.json"
    d = json.loads(record.read_bytes())
    summary = d["summary"]
    if (summary["steps"] != 6 or summary["contrasts"]["buffer_to_combo"]["passed"] != 6
            or d["script"] != digest(Path(__file__).with_name("price_search_checks.py"))
            or any(digest(root/k) != v for k,v in d["inputs"].items())):
        raise ValueError("Missing or stale initial evidence")
    candidate = (tmp/"combo_native/_legacy_native_search/_legacy_native_search.pyd").resolve()
    ids = dict(buffer=digest(native_binary_path()), combo=digest(candidate))
    if (ids["combo"] == ids["buffer"] or any(d["binaries"][k] != v for k,v in ids.items())
            or priority() != 64 or os.environ.get("EM_PRICE_LIVE") != "1"):
        raise ValueError("Use identified builds, live search and Idle priority")
    code = [Path(__file__).with_name(k) for k in METHODS]
    code += [Path("src/emergent_money")/k for k in ("legacy_cycle.py", "legacy_cycle_native.py",
                                                     "long_run.py","engine.py","analytics.py")]
    proof = dict(binaries=ids, controls=digest(record), priority=64, workers=8,
                 methods={p.name:digest(p) for p in code})
    module = read_control(candidate)
    if Path(module.__file__).resolve() != candidate:
        raise ValueError("Wrong extension")
    return proof, module


def originals(root, runs, arm, stamp):
    seed, rule = CASES[arm]
    if arm == "retail":
        trial = root/"price_target_fast_500.json"
        ref = json.loads(trial.read_bytes())
        folder = runs/"price_target_fast"
        if (ref["periods"] != LAST or ref["native"] != stamp or Path(ref["directory"]) != folder
                or ref["config"]["seed"] != seed):
            raise ValueError("Unexpected retail archive")
        with (folder/"metrics.jsonl").open("rb") as stream:
            raw = b"".join(stream.readline() for _ in range(LAST))
        if hashlib.sha256(raw).hexdigest() != ref["metrics_sha256"]:
            raise ValueError("Incomplete or changed original chronology")
        data = {x["cycle"]:(x,None) for x in map(json.loads,raw.splitlines()[FIRST-1:])}
        parent = digest(trial)
        if digest(folder/"state_500/checkpoint_latest.npz") != ref["state_sha256"]:
            raise ValueError("Wrong terminal state")
    else:
        folder = runs/"price_assortment"/f"{seed}_{arm}"
        trial = folder/"complete.json"
        old = json.loads((root/"price_sale_days"/f"100_{seed}_{arm}.json").read_bytes())["inputs"]["manifest"]
        doc = verified(trial, old["history"])
        if (old["native"] != stamp or Path(old["source"]) != folder or doc["manifest"]["arm"] != arm
                or any(digest(folder/f"state_{i}"/f"checkpoint_latest.{ext}") != val
                       for i, signatures in ((450, old["late_start"]), (500, old["end"]))
                       for ext, val in signatures.items())):
            raise ValueError("Changed original economic state")
        data = history(folder, FIRST, LAST)
        parent = digest(trial)
    if set(data) != set(range(FIRST,LAST+1)) or any(len(m)!=78 for m,_ in data.values()):
        raise ValueError("Missing original metrics")
    before = folder/"state_450"
    bookmark = {str(n): {ext: digest(folder/f"state_{n}"/f"checkpoint_latest.{ext}")
                         for ext in ("json","npz")} for n in (FIRST-1,LAST)}
    cfg = json.loads((before/"checkpoint_latest.json").read_bytes())["config"]
    for field in ("population","goods","active_acquaintances","acquaintances",
                  "demand_candidates","supply_candidates"):
        if cfg[field] != (10000 if field == "population" else 100):
            raise ValueError("Not a full-size replay")
    if (cfg["seed"] != seed or cfg["experimental_surplus_rule"] != rule
            or not cfg["experimental_session_replan_after_trade"] or not cfg["experimental_personal_prices"]):
        raise ValueError("Wrong pricing or search policy")
    return folder, data, dict(history=parent, states=bookmark, seed=seed, rule=rule)


def scalars(x):
    return {f.name: (scalars(v) if is_dataclass(v) else v)
            for f in fields(x) if not isinstance(v:=getattr(x,f.name), np.ndarray)}


def arrays_equal(a, b):
    fields_a, fields_b = dict(array_fields(a)), dict(array_fields(b))
    if fields_a.keys() != fields_b.keys() or scalars(a) != scalars(b):
        raise ValueError("Differing state members or scalars")
    for key, x in fields_a.items():
        y = fields_b[key]
        if (x.dtype != y.dtype or x.shape != y.shape or
                not np.array_equal(np.ascontiguousarray(x).reshape(-1).view(np.uint8),
                                   np.ascontiguousarray(y).reshape(-1).view(np.uint8))):
            raise ValueError(f"Different state bytes in {key}")
    return len(fields_a)


def compare_engines(a, b, tick, *, saved=False):
    if (a.cycle != tick or b.cycle != tick or a.config != b.config or a.history != b.history
            or (not saved and any(getattr(a,k) != getattr(b,k) for k in COUNTERS))):
        raise ValueError(f"Different engine or history at {tick}")
    if arrays_equal(a.state, b.state) != 71:
        raise ValueError(f"Unexpected array count at {tick}")


def record(engine, extension, clock, stream, folder, tick):
    with ExitStack() as stack:
        loads = []
        if extension is not None:
            def use():
                loads.append(1)
                return extension
            for m in MODULES:
                stack.enter_context(patch(f"emergent_money.{m}._load_native_search_module", use))
        if clock:
            t0 = perf_counter()
            snap = engine.step()
            t1 = perf_counter()
            metrics = _metrics_payload(snap,engine)
            stream.write(json.dumps(metrics,allow_nan=False)+"\n")
            stream.flush()
            t2 = perf_counter()
            if tick%5 == 0:
                save_checkpoint(engine,folder,compressed=False)
            t3 = perf_counter()
            trace, evidence = None, None
            times = dict(step=t1-t0, report=t2-t1, write=t3-t2, total=t3-t0)
        else:
            engine._inventory_choice_stride = 1_000_000
            snap, trace = step(engine, "optimized", 8)
            metrics = _metrics_payload(snap, engine)
            evidence = decision_hashes(engine, as_trades(engine))
            times = None
        if extension is not None and not loads:
            raise ValueError("The chosen binary was never requested")
    mode = engine._native_basket_execution
    if (engine.cycle != tick or not check_live(engine) or mode["selected"] != "optimized"
            or mode["rayon_workers"] != 8 or not np.all(engine.state.friend_id >= 0)):
        raise ValueError(f"Execution mode or coverage changed at {tick}")
    return snap, metrics, trace, evidence, times


def health(engine):
    info = health_checks(engine)
    if info["nonfinite_fields"] or info["minimum_stock"]<0 or info["retailer_negative_margin_count"]:
        raise ValueError(info)


def paired(engines, modules, streams, folder, tick, reference, clock):
    sequence = NAMES if (tick-FIRST)%2 == 0 else NAMES[::-1]
    result = {k: record(engines[k], modules[k], clock, streams[k], folder/k, tick) for k in sequence}
    (sa,ma,a,ea,_),(sb,mb,b,eb,_) = [result[k] for k in NAMES]
    if not clock:
        try:
            assert_decisions(a,b)
        except AssertionError as issue:
            raise AssertionError(f"Cycle {tick}: {issue}") from issue
    if (sa!=sb or ma!=mb or ma!=reference[0] or ea!=eb
            or not clock and reference[1] is not None and ea!=reference[1]):
        raise ValueError(f"Result does not match historical decisions at {tick}")
    compare_engines(*(engines[k] for k in NAMES), tick)
    health(engines["combo"])
    r = dict(cycle=tick, first=sequence[0], attempts=sa.proposed_trade_count,
             accepted=sa.accepted_trade_count, saved=tick%5==0 and clock)
    if clock:
        r["times"] = {k: result[k][-1] for k in NAMES}
    else:
        r["decisions"] = ea
        r["trace"] = hashlib.sha256(memoryview(a).cast("B") if a.size else b"").hexdigest()
        for e in engines.values():
            del e._price_attempts
    return r


def scores(records):
    if not records or len(records)%2:
        raise ValueError("Need equal numbers of both execution orders")
    ratios = {k: [] for k in ("all", *NAMES)}
    for r in records:
        x = r["times"]
        for data in x.values():
            if (not all(isfinite(data[k]) and data[k]>=0 for k in CLOCKS)
                    or abs(sum(data[k] for k in CLOCKS[:3])-data["total"])>1.e-6
                    or data["step"]<=0):
                raise ValueError("Invalid pair duration")
        q = x["buffer"]["total"]/x["combo"]["total"]
        for k in ("all",r["first"]):
            ratios[k].append(q)
    if len(ratios["buffer"]) != len(ratios["combo"]):
        raise ValueError("Execution orders not balanced")
    totals = {k: {u:sum(r["times"][k][u] for r in records) for u in CLOCKS} for k in NAMES}
    gains = [q for q in ratios["all"] if q>1.]
    center = median(ratios["all"])
    mad = median(abs(q-center) for q in ratios["all"])
    return dict(n=len(records), sums=totals, wins=len(gains), ratio=center, mad=mad,
                by_first={k:median(ratios[k]) for k in NAMES},
                ratio_total=totals["buffer"]["total"]/totals["combo"]["total"],
                speed_step=totals["buffer"]["step"]/totals["combo"]["step"],
                passed=(len(gains)*4>=3*len(records) and center>1+max(.02,mad)
                        and all(median(ratios[k])>1. for k in NAMES)))


def totals(rows, clock):
    if len(rows) != LAST-FIRST+1:
        raise ValueError("Incomplete continuation")
    for t, r in enumerate(rows, FIRST):
        if (r["cycle"]!=t or r["first"]!=NAMES[(t-FIRST)%2] or r["saved"]!=(clock and t%5==0)
                or not 0 < r["accepted"] <= r["attempts"]):
            raise ValueError("Missing or repeated continuation row")
        if clock:
            if "trace" in r or set(r["times"]) != set(NAMES):
                raise ValueError("Cycle not measured as a pair")
        elif len(r["trace"]) != 64 or len(r["decisions"]) != 12 or "times" in r:
            raise ValueError("Invalid audit")
    summary = dict(steps=len(rows), attempts=sum(r["attempts"] for r in rows),
                   accepted=sum(r["accepted"] for r in rows))
    if clock:
        summary.update(all=scores(rows), saved=scores([x for x in rows if x["saved"]]),
                       usual=scores([x for x in rows if not x["saved"]]))
    return summary


def build_engines(path):
    return {k:load_checkpoint(path) for k in NAMES}


def reproduce(folder, controls, module, work, clock, proof):
    first, last = folder/"state_450", folder/"state_500"
    modules = dict(buffer=None, combo=module)
    engines = build_engines(first)
    compare_engines(*engines.values(), FIRST-1, saved=True)
    records = []
    restarts = []
    with ExitStack() as stack:
        streams = {k: stack.enter_context((work/f"{k}.jsonl").open("x", encoding="utf-8"))
                   if clock else None for k in NAMES}
        if clock:
            paired(engines, modules, streams, work, FIRST, controls[FIRST], True)
            for stream in streams.values():
                stream.seek(0)
                stream.truncate()
            del engines
            engines = build_engines(first)
        for t in range(FIRST,LAST+1):
            item = paired(engines, modules, streams, work, t, controls[t], clock)
            if clock:
                observed = proof["rows"][t-FIRST]
                if any(observed[k]!=item[k] for k in ("cycle","attempts","accepted")):
                    raise ValueError("Different execution with tracing disabled")
                if item["saved"]:
                    for k, e in engines.items():
                        if verify_checkpoint(e,work/k) != 71:
                            raise ValueError("Incomplete scheduled checkpoint")
            records.append(item)
            if t == MID:
                if not clock:
                    save_checkpoint(engines["combo"], work/"combo", compressed=False)
                del engines["combo"]
                engines["combo"] = load_checkpoint(work/"combo")
                compare_engines(engines["buffer"], engines["combo"], t, saved=True)
                restarts.append(t)
            if t%5==0:
                print(folder.name, t, "timed" if clock else "traced", item["attempts"], flush=True)
    if clock:
        for k in NAMES:
            rows = [json.loads(x) for x in (work/f"{k}.jsonl").read_bytes().splitlines()]
            if rows != [controls[i][0] for i in range(FIRST,LAST+1)]:
                raise ValueError("Different written history")
    expected = load_checkpoint(last)
    for e in engines.values():
        compare_engines(e, expected, LAST, saved=True)
    return dict(rows=records, totals=totals(records,clock), restarts=restarts,
                state_arrays=71, metrics=78, counters=len(COUNTERS), end_matches=True)


def validate(data, criteria, clock):
    if (data["criteria"]!=criteria or data["restarts"]!=[MID] or not data["end_matches"]
            or data["state_arrays"]!=71 or data["metrics"]!=78 or data["counters"]!=9
            or data["totals"]!=totals(data["rows"],clock)):
        raise ValueError("Unmatched or inconsistent paired replay")


def run(root, runs, tmp, clock):
    identity, module = credentials(root,tmp)
    stage = "timed" if clock else "trace"
    base = root/"price_search_continuity"
    base.mkdir(exist_ok=True)
    meta = {}
    for arm in CASES:
        folder, records, state = originals(root, runs, arm, identity["binaries"]["buffer"])
        criteria = dict(**identity, reference=state, columns=list(FIELDS), arm=arm)
        meta[arm] = folder, records, criteria
    paths = {}
    if clock:
        gate = json.loads((root/"price_search_continuity_trace.json").read_bytes())
        for arm, (_, _, criteria) in meta.items():
            previous = verified(base/f"{arm}_trace.json",gate["panels"][arm]["sha256"])
            validate(previous,criteria,False)
            paths[arm] = previous
    out = {}
    for arm,(folder, records, criteria) in meta.items():
        dest = base/f"{arm}_{stage}.json"
        if clock:
            criteria = dict(**criteria, traced=digest(base/f"{arm}_trace.json"))
        if dest.exists():
            data = json.loads(dest.read_bytes())
        else:
            with tempfile.TemporaryDirectory(dir=tmp) as scratch:
                r = reproduce(folder,records,module,Path(scratch),clock,paths.get(arm))
                data = dict(criteria=criteria, **r)
            validate(data,criteria,clock)
            _atomic_write_json(dest,data)
        validate(data,criteria,clock)
        out[arm] = dict(sha256=digest(dest), **data["totals"])
    result = dict(mode=stage, panels=out, identity=identity, first=FIRST, last=LAST,
                  scope="Independent optimized engines. Trace excludes timing. Timed includes step, "
                        "78-field report, journal flush and scheduled uncompressed state writes. "
                        "Excludes verification, switching builds, warmup and restarts.")
    _atomic_write_json(root/f"price_search_continuity_{stage}.json", result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("experiment_results"))
    p.add_argument("--runs",type=Path,default=Path("runs"))
    p.add_argument("--tmp",type=Path,default=Path("tmp"))
    p.add_argument("--mode",choices=("trace","timed"),required=True)
    args = p.parse_args()
    _worker_setup(8)
    os.environ["EM_NATIVE_BASKET_SEARCH"] = "optimized"
    os.environ.pop("EM_PROFILE_BASKET",None)
    with AwakeGuard():
        run(args.results,args.runs,args.tmp,args.mode=="timed")
