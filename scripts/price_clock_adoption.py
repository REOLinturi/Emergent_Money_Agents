"""Separate a shared basket's content, update timing and market feedback after c401."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path, health_checks
from emergent_money.power_guard import AwakeGuard
from emergent_money.long_run import _atomic_write_json, load_checkpoint
from scripts.acceptance_history import digest
from scripts.audit_price_search import assert_decisions, FIELDS
from scripts.benchmark_basket_production import clone
from scripts.benchmark_price_search import priority
from scripts.price_clock import PANELS, PAIRS, POLICIES, cases, offset, step, same_state
from scripts.price_clock_basket import BRANCHES, PERIODS, EXTRA, contrast
from scripts.price_clock_summary import observe, panels, read
from scripts.price_network_stats import distribution
from scripts.price_network_summary import across, same_keys
from scripts.run_price_network import put_arrays

# (calendar of basket inputs, delayed for people whose turn has not yet started)
MODES = {
    "original": (None, False),
    "common": ("control", False),
    "adopt_common": ("control", True),
    "adopt_own": ("own", True),
    "adopt_free": (None, True),
}
FIELDS_TO_COMPARE = ("living", "fixed", "income", "target", "production", "active", "passive", *EXTRA)
COMPARISONS = (("common", "adopt_common"), ("original", "adopt_own"),
               ("original", "adopt_free"), ("adopt_own", "adopt_free"))
CHECKS = {402, 451}


def apply_calendar(e, t, path, delayed):
    n, m = e.config.population, e.config.goods
    if e.cycle != t-1 or not 401 <= t <= 500:
        raise ValueError("Invalid clock")
    live = e.state.market.elastic_need
    if path is not None:
        if path.shape != (100, m) or path.dtype != live.dtype:
            raise ValueError("Invalid control calendar")
        if t == 401:
            np.testing.assert_array_equal(live, path[0], strict=True)
        else:
            np.testing.assert_array_equal(e.state.market.previous_elastic_need, path[t-402], strict=True)
        live[...] = path[t-401]
    if not np.isfinite(live).all() or np.any(live <= 0):
        raise ValueError("Invalid supplementary weights")
    e._price_clock_adopt = delayed and t > 401
    return live.copy()


def act(e, start, delayed, mode="optimized"):
    e._price_clock_adopt = delayed
    e._price_clock_adopted = None
    data = step(e, start, mode)
    want = (e.cycle, e.config.population, e.config.goods) if delayed else None
    if e._price_clock_adopted != want:
        raise ValueError("Not every person took exactly one new basket")
    return data


def matches(e, first, alt, other):
    assert_decisions(first[2], other[2])
    np.testing.assert_array_equal(first[3], other[3], strict=True)
    if other[1] != first[1]:
        raise ValueError("Different payoffs, decisions or ledger")
    same_state(e, alt)


def difference(shared, own, start, n):
    length = min(len(shared), len(own))
    pos = np.flatnonzero(np.any(shared[:length].view(np.uint64) != own[:length].view(np.uint64), axis=1))
    if not len(pos) and len(own) == len(shared):
        return None
    i = int(pos[0]) if len(pos) else length
    def describe(arr):
        if i >= len(arr):
            return None
        row = dict(zip(FIELDS, arr[i].tolist(), strict=True))
        who, peer = ((int(row[k])-start) % n for k in ("actor", "peer"))
        return dict(**row, actor_turn=who, peer_turn=peer, waiting=who < peer)
    return dict(index=i, shared=describe(shared), adopted=describe(own))


def probe(e, first):
    # At equal weights, both schedules must make identical consecutive decisions.
    current, old = (x.copy() for x in (e.state.market.elastic_need, e.state.market.previous_elastic_need))
    a, b = clone(e), clone(e)
    a.state.market.elastic_need[...] = old
    b.state.market.elastic_need[...] = old
    l, r = act(a,first,False), act(b,first,True)
    matches(a,l,b,r)
    x, y = clone(e), clone(e)
    original, local = act(x, first, False), act(y, first, True)
    evidence = difference(original[2], local[2], first, e.config.population)
    if evidence is not None and not any(q and q["waiting"] for q in (evidence["shared"],evidence["adopted"])):
        # When an opportunity vanishes the next logged action can even be by a new actor.
        raise ValueError("First differing option does not involve a waiting partner")
    return dict(equal_weights=len(l[2]), changed=int((current != old).sum()), evidence=evidence,
                old=old.tolist(), next=current.tolist())


def schedule_trial(source, branch, folder, mode, path, prior):
    e = clone(source)
    parts = {k: [] for k in PANELS + EXTRA}
    baskets = []
    audit = {}
    trail = hashlib.sha256()
    historical = hashlib.sha256()
    worst = 0.
    trades = attempts = 0
    controls = {entry["last"]:entry["trace"] for entry in prior}
    for t in range(401, 501):
        n = e.config.population
        w = apply_calendar(e, t, path, MODES[mode][1])
        first = offset(branch, n, t)
        delayed = e._price_clock_adopt
        if t == 402 and mode == "adopt_free":
            audit["entry"] = probe(e, first)
        compare = delayed and (t == 402 or (mode == "adopt_free" and t in CHECKS))
        ref = clone(e) if compare else None
        result = act(e, first, delayed)
        if compare:
            alt = act(ref, first, True, "reference")
            matches(e, result, ref, alt)
            audit[str(t)] = dict(attempts=len(alt[2]), trades=len(alt[3]), trace=alt[1]["decisions"])
        a, row, offers, flow = result
        np.testing.assert_array_equal(e.state.market.previous_elastic_need,w,strict=True)
        for k, flag in (("inventory", 1), ("consumption", 0)):
            a[k] = np.bincount(flow["actor"][flow["inventory"] == flag], minlength=n)
        if not np.array_equal(a["active"], a["inventory"] + a["consumption"]):
            raise ValueError("Stage ledger differs from initiated count")
        for k in parts:
            parts[k].append(a[k])
        baskets.append(w)
        trades += len(flow)
        attempts += len(offers)
        line = json.dumps(row, sort_keys=True, allow_nan=False).encode()
        if mode == "original":
            historical.update(line)
            if t in controls:
                if historical.hexdigest() != controls[t]:
                    raise ValueError(f"Original trial changed: {branch}, cycle {t}")
                historical = hashlib.sha256()
        if t == 401:
            opening = row["decisions"]
        if t == 402:
            following = row["decisions"]
        trail.update(line)
        worst = max(worst,row["checks"]["max_error_fraction"])
    health = health_checks(e)
    if health["nonfinite_fields"] or health["minimum_stock"] < 0 or health["retailer_negative_margin_count"]:
        raise ValueError("Invalid stock, spread or state")
    series = {k: np.stack(v) for k,v in parts.items()}
    pathfile = folder/f"{mode}_{branch}.npz"
    put_arrays(pathfile,dict(**series,basket=np.stack(baskets)))
    return dict(start=401, end=500, mode=mode, branch=branch, trades=trades, attempts=attempts,
                file=pathfile.name, sha=digest(pathfile), trail=trail.hexdigest(),
                first=opening, second=following, audit=audit,worst=worst)


def evaluate(state):
    """Use ranks of individual period averages, not daily ranks nor levels of the best decile."""
    out = {}
    for start, finish in PERIODS:
        segment = slice(start-401,finish-400)
        window = {}
        for mode, branches in state.items():
            same_keys(branches,BRANCHES)
            window[mode] = {}
            for k in FIELDS_TO_COMPARE:
                group = {branch:panel[k][segment].mean(axis=0,dtype=float)
                         for branch,panel in branches.items()}
                stats = {b:observe(r, group["control"]) for b,r in group.items()}
                if k in ("living","fixed"):
                    for b, r in group.items():
                        stats[b].update(distribution(r))
                window[mode][k] = dict(
                    units=contrast({k:v["gap_units"] for k,v in stats.items()}),
                    rank=contrast({k:v["gap"] for k,v in stats.items()}),
                    stats=stats)
        out[f"{start}_{finish}"] = window
    return out


def restore(folder, result, mode, branch, n, m):
    if (result["mode"] != mode or result["branch"] != branch
            or result["start"] != 401 or result["end"] != 500
            or result["sha"] != digest(folder/result["file"]) or result["worst"] > 1.):
        raise ValueError("Invalid trial inputs or hash")
    with np.load(folder/result["file"]) as saved:
        same_keys(saved.files, (*PANELS, *EXTRA, "basket"))
        record = dict(saved)
    for k,x in record.items():
        cols = m if k == "basket" else n
        if x.shape != (100,cols) or not np.isfinite(x).all():
            raise ValueError(f"Different size or value in {k}")
    if record["active"].sum() != result["trades"] or result["trades"] > result["attempts"]:
        raise ValueError("Inconsistent ledger")
    np.testing.assert_array_equal(record["inventory"]+record["consumption"],record["active"])
    return record


def one(case, args, current):
    folder = args.root/case.name
    folder.mkdir(parents=True,exist_ok=True)
    ref = args.clock/case.name
    parts, proof = read(ref,case,args.source,args.audit)
    origin = args.start/case.name
    saved = json.loads((origin/"verified.json").read_bytes())
    reports = json.loads(args.earlier.read_bytes())
    verified = reports["checks"][case.name]
    if (digest(origin/"verified.json") != verified["sha"]
            or saved["inputs"]["control"] != proof["marker"]
            or saved["opening"] != verified["opening"]):
        raise ValueError("The opening branches do not match")
    for suffix,key in (("npz","arrays"),("json","meta")):
        if digest(origin/f"opener/checkpoint_latest.{suffix}") != verified["opening"][key]:
            raise ValueError("Invalid state at c400")
    base = load_checkpoint(origin/"opener")
    cfg = base.config
    if base.cycle != 400 or cfg != case.config(1) or (cfg.population,cfg.goods) != (3000,30):
        raise ValueError("Invalid opening history")
    manifest = dict(**current, case=case.name, replay=verified["sha"], clock=proof["marker"])
    stamp = folder/"trial.json"
    if stamp.exists():
        if json.loads(stamp.read_bytes()) != manifest:
            raise ValueError("Different intervention or history")
    else:
        _atomic_write_json(stamp,manifest)
    proof = {}
    state = {}
    for mode,(path, delayed) in MODES.items():
        state[mode], proof[mode] = {}, {}
        for branch in BRANCHES:
            # When both prescribed calendars are the same, use one actual calculation.
            alias = {"common":"original","adopt_own":"adopt_common"}.get(mode)
            if alias and branch=="control":
                state[mode][branch] = state[alias][branch]
                proof[mode][branch] = dict(alias=alias)
                continue
            reference = [r for r in parts[branch] if r["first"]>=401]
            if reference[0]["first"]!=401 or reference[-1]["last"]!=500:
                raise ValueError("Invalid post-opening reference")
            timeline = None if path is None else state["original"][
                branch if path=="own" else path]["basket"]
            mark = folder/f"{mode}_{branch}.json"
            if mark.exists():
                result = json.loads(mark.read_bytes())
            else:
                result = schedule_trial(base,branch,folder,mode,timeline,reference)
                _atomic_write_json(mark,result)
            entry = restore(folder,result,mode,branch,cfg.population,cfg.goods)
            if timeline is not None:
                np.testing.assert_array_equal(entry["basket"],timeline,strict=True)
            if mode=="original":
                old = panels(ref,reference,cfg.population)
                for k,v in old.items():
                    np.testing.assert_array_equal(entry[k],v,strict=True)
            else:
                if result["first"] != proof["original"][branch]["first"]:
                    raise ValueError("First turn cannot change before the intervention")
                for k,v in state["original"][branch].items():
                    np.testing.assert_array_equal(v[0],entry[k][0],strict=True)
                if delayed:
                    expected = CHECKS if mode == "adopt_free" else {402}
                    if not all(str(i) in result["audit"] for i in expected):
                        raise ValueError("Missing complete search check")
                    if mode == "adopt_free":
                        before = proof["adopt_common" if branch=="control" else "adopt_own"][branch]
                        if before["second"] != result["second"]:
                            raise ValueError("Different own basket at first intervention")
            proof[mode][branch] = result
            state[mode][branch] = entry
        print(case.name, mode, "verified", flush=True)
    stats = evaluate(state)
    dest = folder/"verified.json"
    _atomic_write_json(dest,dict(trial=manifest, checks=proof, periods=stats))
    return stats, dict(sha=digest(dest),checks=proof)


def report(stats):
    same_keys(stats, [pair[0] for pair in PAIRS])
    results = {}
    for a,b in PERIODS:
        key = f"{a}_{b}"
        group = {}
        for f in FIELDS_TO_COMPARE:
            def table(mode, attr, item):
                return {s:[v[key][mode][f][attr][item]] for s,v in stats.items()}
            row = {}
            for scale in ("rank","units"):
                entries = {}
                for contrast_name in ("net","mature","pulse"):
                    items = {mode:table(mode,scale,contrast_name) for mode in MODES}
                    entry = {k:across(t) for k,t in items.items()}
                    for first, last in COMPARISONS:
                        entry[first+"_minus_"+last] = across(
                            {s:[items[first][s][0]-items[last][s][0]] for s in stats})
                    entries[contrast_name] = entry
                row[scale] = entries
            names = ("mean","gini","median","mae_rank") if f in ("living","fixed") else ("mean",)
            row["balance"] = {mode:{branch:{k:across({s:[data[key][mode][f]["stats"][branch][k]]
                                                       for s,data in stats.items()}) for k in names}
                                      for branch in BRANCHES} for mode in MODES}
            group[f] = row
        results[key] = group
    return results


def run(args):
    sources = {"price_clock_adoption.py","price_clock_adoption.patch","price_clock.py",
               "price_clock_summary.py","price_clock_basket.py","price_network_accounts.py",
               "price_network_summary.py","price_network_stats.py"}
    current = dict(earlier=digest(args.earlier),native=digest(native_binary_path()),
                   priority=priority(),methods={s:digest(Path(__file__).with_name(s)) for s in sources})
    result = dict(trial=current,policies={},checks={})
    for arm in POLICIES:
        experiments = {}
        for case in cases(PAIRS,[arm])[::4]:
            experiments[case.talent], result["checks"][case.name] = one(case,args,current)
        result["policies"][arm] = report(experiments)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path("runs/price_network"))
    p.add_argument("--start", type=Path, default=Path("runs/price_clock_basket"))
    p.add_argument("--clock", type=Path, default=Path("runs/price_clock"))
    p.add_argument("--audit", type=Path, default=Path("experiment_results/price_clock_audit.json"))
    p.add_argument("--earlier", type=Path, default=Path("experiment_results/price_clock_basket.json"))
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out, run(args))
