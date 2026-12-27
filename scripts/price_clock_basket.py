"""Separate changes to the common supplementary basket from changes to the turn boundary."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path, health_checks
from emergent_money.power_guard import AwakeGuard
from emergent_money.long_run import _atomic_write_json, load_checkpoint, save_checkpoint
from scripts.acceptance_history import digest
from scripts.audit_price_search import assert_decisions
from scripts.benchmark_basket_production import clone
from scripts.benchmark_price_search import priority
from scripts.price_clock import (PANELS, PAIRS, POLICIES, base_trial, cases, offset, step,
                                 same_state)
from scripts.price_clock_summary import observe, panels, read
from scripts.price_network_stats import distribution
from scripts.price_network_summary import across, same_keys
from scripts.run_price_network import put_arrays

BRANCHES = ("control", "pulse", "mature")
PERIODS = ((401, 401), (402, 402), (402, 410), (411, 450), (451, 500), (401, 500))
EXTRA = ("consumption", "inventory")


def threshold_changes(state, old, updated):
    """F32 thresholds, exact inventory, with role-specific acceptance."""
    base, stock = state.base_need, state.stock
    if (stock.dtype != np.float64 or base.dtype != np.float32
            or not np.isfinite(stock).all() or stock.shape != base.shape):
        raise ValueError("Expected valid double inventory and f32 baskets")
    extra = np.maximum(state.needs_level[:, None] - np.float32(1), np.float32(0))
    def gates(x):
        if (x.shape != base.shape[1:] or x.dtype != base.dtype or
                not np.isfinite(x).all() or (x <= 0).any()):
            raise ValueError("Unexpected supplementary basket")
        need = base + extra * x
        cap = np.where(state.role == 11, state.stock_limit, need)
        return stock > need + np.float32(1), stock < cap - np.float32(1)

    changes = {}
    for label, before, after in zip(("supply", "accept"), gates(old), gates(updated), strict=True):
        changes[label+"_open"] = int((~before & after).sum())
        changes[label+"_close"] = int((before & ~after).sum())
    changes["above_base"] = int(np.count_nonzero(extra))
    changes["cells"] = int(stock.size)
    changes["relative_l1"] = float(np.abs((updated.astype(float) - old)).sum()/old.sum(dtype=float))
    return changes


def contrast(d):
    same_keys(d, BRANCHES)
    c, p, m = (float(d[k]) for k in BRANCHES)
    return dict(mature=(c-m)/2, pulse=(c-p)/2, net=(p-m)/2)


def windows(original, pinned):
    results = {}
    for start, end in PERIODS:
        segment = slice(start-401, end-400)
        group = {}
        for label, experiments in (("normal", original), ("fixed_supplement", pinned)):
            same_keys(experiments, BRANCHES)
            cases_by_field = {}
            for k in PANELS + EXTRA:
                if label == "normal" and k in EXTRA:
                    continue
                values = {}
                for name in BRANCHES:
                    x = experiments[name][k]
                    if (x.ndim != 2 or x.shape[0] != 100 or
                            not np.isfinite(x[segment]).all()):
                        raise ValueError("Bad clock series")
                    values[name] = x[segment].mean(axis=0, dtype=float)
                rows = {name: observe(v, values["control"]) for name, v in values.items()}
                if k in ("living", "fixed"):
                    for name, v in values.items():
                        rows[name].update(distribution(v))
                cases_by_field[k] = dict(
                    units=contrast({name: row["gap_units"] for name,row in rows.items()}),
                    rank=contrast({name: row["gap"] for name,row in rows.items()}),
                    values=rows)
            group[label] = cases_by_field
        results[f"{start}_{end}"] = group
    return results


def read_branch(folder, part, n):
    if digest(folder/part["file"]) != part["sha"]:
        raise ValueError("Stale pinned series")
    main = panels(folder, [part], n)
    with np.load(folder/part["stages"]) as a:
        if digest(folder/part["stages"]) != part["stage_sha"]:
            raise ValueError("Stale stage counts")
        same_keys(a.files, EXTRA)
        for k in EXTRA:
            main[k] = a[k]
            if main[k].shape != main["active"].shape or np.any(main[k] < 0):
                raise ValueError("Unaligned counts")
        np.testing.assert_array_equal(main["active"], main["inventory"]+main["consumption"])
    return main


def opening(case, source, folder, refs):
    # Recovering from a completed opener is safe only with an identical trace.
    marker = folder/"opening.json"
    location = folder/"opener"
    if marker.is_file():
        record = json.loads(marker.read_bytes())
        if (record["end"] != refs[400]["decisions"] or
                record["arrays"] != digest(location/"checkpoint_latest.npz") or
                record["meta"] != digest(location/"checkpoint_latest.json")):
            raise ValueError("Unmatched saved opener")
        e = load_checkpoint(location)
    else:
        e = case.fresh()
        trades = 0
        traces = hashlib.sha256()
        for t in range(1,401):
            _, row, _, _ = step(e, 0)
            if any(row[k] != refs[t][k] for k in ("decisions","checks","metrics","cycle")):
                raise ValueError(f"Different control in {source} at {t}")
            trades += row["metrics"]["accepted_trade_count"]
            traces.update(json.dumps(row,sort_keys=True,allow_nan=False).encode())
        save_checkpoint(e, location, compressed=False)
        same_state(e, load_checkpoint(location))
        record = dict(end=refs[400]["decisions"], trace=traces.hexdigest(), trades=trades,
                      arrays=digest(location/"checkpoint_latest.npz"),
                      meta=digest(location/"checkpoint_latest.json"))
        _atomic_write_json(marker, record)
        print(case.name, "1:400 matched", flush=True)
    if e.config != case.config(1) or e.cycle != 400:
        raise ValueError("Different simulation")
    return e,record


def verify_step(e, first):
    # This includes the actual first post-publication step with the old basket.
    reference = clone(e)
    slow = step(reference, first, "reference")
    fast = step(e, first)
    assert_decisions(slow[2], fast[2])
    np.testing.assert_array_equal(slow[3], fast[3], strict=True)
    if slow[1] != fast[1]:
        raise ValueError("Not the same statistics or ledger")
    same_state(reference, e)
    return fast


def snapshot(e, name, frozen):
    first = offset(name, e.config.population, e.cycle+1)
    if e.cycle > 400:
        e.state.market.elastic_need[...] = frozen
    entry = verify_step(e, first) if e.cycle == 401 else step(e, first)
    a, row, _, trades = entry
    np.testing.assert_array_equal(e.state.market.previous_elastic_need, frozen, strict=True)
    for k, flag in (("inventory", 1), ("consumption", 0)):
        a[k] = np.bincount(trades["actor"][trades["inventory"] == flag], minlength=e.config.population)
    np.testing.assert_array_equal(a["active"], a["inventory"] + a["consumption"])
    return a, row


def pinned(e, folder, name, frozen, expected, first_row):
    data = {k: [] for k in PANELS + EXTRA}
    trail = hashlib.sha256()
    count = 0
    proposal = None
    worst = 0.
    for t in range(401, 501):
        a, row = snapshot(e, name, frozen)
        if t == 401:
            for k in PANELS:
                np.testing.assert_array_equal(a[k], expected[k][0], strict=True, err_msg=k)
            if name == "control":
                if any(row[k] != first_row[k] for k in ("decisions","checks","metrics","cycle")):
                    raise ValueError("Unpinned start changed")
            proposal = threshold_changes(e.state, frozen, e.state.market.elastic_need)
            history = row["decisions"]
            initial_trace = hashlib.sha256(json.dumps(row,sort_keys=True,allow_nan=False).encode()).hexdigest()
        if e.cycle != t:
            raise ValueError("Out-of-order cycle")
        for k in data:
            data[k].append(a[k])
        worst = max(worst, row["checks"]["max_error_fraction"])
        count += row["metrics"]["accepted_trade_count"]
        trail.update(json.dumps(row,sort_keys=True,allow_nan=False).encode())
    ok = health_checks(e)
    if ok["nonfinite_fields"] or ok["minimum_stock"] < 0 or ok["retailer_negative_margin_count"]:
        raise ValueError("Invalid trial")
    out = folder/f"{name}_401_500.npz"
    stages = folder/f"{name}_stages.npz"
    put_arrays(out, {k: np.stack(data[k]) for k in PANELS})
    put_arrays(stages, {k: np.stack(data[k]) for k in EXTRA})
    result = dict(first=401,last=500,file=out.name,sha=digest(out),trades=count,
                  opening=proposal,initial=history,initial_trace=initial_trace,trace=trail.hexdigest(),worst=worst,
                  stages=stages.name,stage_sha=digest(stages))
    _atomic_write_json(folder/f"{name}.json", result)
    print(folder.name, name, "verified", flush=True)
    return result


def one(case, args):
    folder = args.root/case.name
    folder.mkdir(parents=True, exist_ok=True)
    source = args.source/case.name
    refs, _ = base_trial(source,case)
    n = case.config(1).population
    parts, info = read(args.clock/case.name, case, args.source, args.audit)
    signature = dict(control=info["marker"], audit=digest(args.audit),
                     native=digest(native_binary_path()), method=digest(Path(__file__)),
                     stats=digest(Path(__file__).with_name("price_clock_summary.py")),
                     helpers={f:digest(Path(__file__).with_name(f))
                              for f in ("price_network_stats.py","price_network_summary.py")})
    if signature["native"] != json.loads(args.audit.read_bytes())["native"]:
        raise ValueError("Requires the verified isolated clock library")
    stamp = folder/"inputs.json"
    if stamp.is_file():
        if json.loads(stamp.read_bytes()) != signature:
            raise ValueError("Different inputs for a paused trial")
    else:
        _atomic_write_json(stamp, signature)
    base, proof = opening(case, source, folder, refs)
    constant = base.state.market.elastic_need.copy()
    normal, fixed, log = {}, {}, {}
    for branch in BRANCHES:
        rows = [r for r in parts[branch] if r["first"] >= 401]
        if rows[0]["first"] != 401 or rows[-1]["last"] != 500:
            raise ValueError("Missing mature period")
        normal[branch] = panels(args.clock/case.name, rows, n)
        marker = folder/f"{branch}.json"
        part = (json.loads(marker.read_bytes()) if marker.is_file() else
                pinned(clone(base), folder, branch, constant, normal[branch], refs[401]))
        fixed[branch] = read_branch(folder, part, n)
        for k in PANELS:
            np.testing.assert_array_equal(fixed[branch][k][0],normal[branch][k][0],strict=True)
        log[branch] = part
        if branch != "control" and part["initial_trace"] != rows[0]["trace"]:
            raise ValueError("Cycle 401 on a moved schedule did not replay")
    if log["pulse"]["opening"] != log["mature"]["opening"]:
        raise ValueError("Different common impulses")
    data = windows(normal, fixed)
    _atomic_write_json(folder/"verified.json", dict(inputs=signature, opening=proof, hashes=log,
                                                  observations=data, basket=constant.tolist()))
    return data, dict(opening=proof, branches=log, sha=digest(folder/"verified.json"))


def summarize(group):
    same_keys(group,[pair[0] for pair in PAIRS])
    results = {}
    for start,end in PERIODS:
        key = f"{start}_{end}"
        out = {}
        for field in PANELS+EXTRA:
            for index in ("units", "rank"):
                for effect in ("mature","pulse","net"):
                    def get(name, seed):
                        return group[seed][key][name][field][index][effect]
                    series = {s: [get("fixed_supplement", s)] for s in group}
                    stats = dict(pinned=across(series))
                    if field not in EXTRA:
                        stats["normal"] = across({s:[get("normal",s)] for s in group})
                        stats["normal_minus_pinned"] = across({
                            s:[get("normal",s) - get("fixed_supplement",s)] for s in group})
                    out.setdefault(field,{}).setdefault(index,{})[effect] = stats
            if field in ("living","fixed"):
                out[field]["distribution"] = {
                    case:{b:{v:across({s:[x[key][case][field]["values"][b][v]]
                                     for s,x in group.items()})
                             for v in ("mean","median","gini","mae_rank")}
                          for b in BRANCHES} for case in ("normal","fixed_supplement")}
        results[key] = out
    return results


def run(args):
    record = dict(native=digest(native_binary_path()),priority=priority(),
                  method=digest(Path(__file__)), checks={}, policies={})
    for arm in POLICIES:
        group = {}
        for case in cases(PAIRS,[arm])[::4]:
            group[case.talent], record["checks"][case.name] = one(case,args)
        record["policies"][arm] = summarize(group)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/price_network"))
    parser.add_argument("--clock", type=Path, default=Path("runs/price_clock"))
    parser.add_argument("--audit", type=Path, default=Path("experiment_results/price_clock_audit.json"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(options.out,run(options))
