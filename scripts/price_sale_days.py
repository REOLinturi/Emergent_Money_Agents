"""Did people in the delivery chain repeatedly sell substantial quantities?

Read-only observer: physical transfers are dated by settlement ID, never by
production or use. Include only production consumed inside the same half.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json, _metrics_payload, load_checkpoint
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import check_live
from scripts.mature_capture import as_trades, check_state
from scripts.observe_price_chains import history
from scripts.price_assortment_routes import settings, slices
from scripts.price_chain_events import POLICIES, LONG, RETURN, UNKNOWN
from scripts.price_chain_repeats import classify
from scripts.price_chain_routes import CUTS
from scripts.price_collection_joint import FIRST, MID, END, START
from scripts.price_assortment_budgets import INITIAL
from scripts.price_ladder import evaluate, analyze
from scripts.price_ladder_followup import read_records, check_actual, follow
from scripts.price_lot_sources import KEYS, Chronological
from scripts.run_price_trials import decision_hashes

LENGTH = END - MID
JOBS = ("onward", "last_relay", "farm_hub", "collector_wholesale")
EXAMPLE = (15, 6031, 6423)
METHODS = ("price_sale_days.py", "run_price_trials.py", "mature_capture.py", "benchmark_price_search.py",
           "price_ladder.py", "price_ladder_followup.py", "price_assortment_budgets.py",
           "price_welfare_audit.py")


def goods_by_period(rows):
    if (np.any(rows["tick"] < FIRST) or np.any(rows["tick"] > END)
            or np.any(rows["birth"] > rows["tick"]) or np.any(rows["qty"] <= 0)
            or not np.isfinite(rows["qty"]).all()):
        raise ValueError("Invalid consumption window or quantity")
    known = ((rows["flags"] & (LONG | RETURN | UNKNOWN)) == 0) & (rows["length"] >= 2)
    if np.any(known & (rows["length"] > rows["route"].shape[1])):
        raise ValueError("Unmarked truncation")
    return (rows[known & (rows["birth"] >= FIRST) & (rows["tick"] <= MID)],
            rows[known & (rows["birth"] > MID)])


def movements(rows, n, ends, *, last=False):
    """Produce (person, next recipient, sale date, delivered qty) per parcel."""
    route = rows["route"]
    if last:
        i = np.arange(len(rows))
        j = rows["length"].astype(int)-1
        if np.any(j < 2):
            raise ValueError("Missing retail intermediary")
        who, peer, sale = route[i, j-1], route[i, j], rows["latest"]
    else:
        if np.any(rows["length"] < 4):
            raise ValueError("First intermediary did not supply another intermediary")
        who, peer, sale = route[:, 1], route[:, 2], rows["second"]
    if (len(ends) != 2 * LENGTH or np.any(np.diff(ends) < 0) or np.any(who >= n)
            or np.any(peer >= n) or np.any(who == peer) or np.any(sale == 0)):
        raise ValueError("Unidentified sale or counterparty")
    day = FIRST + np.searchsorted(ends, sale, side="left")
    if np.any(day < rows["birth"]) or np.any(day > rows["tick"]):
        raise ValueError("Transfer outside the recorded lifetime of the good")
    return who.astype(np.int64), peer, day, rows["qty"]


def jobs(lots, n, ends):
    forward = lots[lots["length"] >= 4]
    legs = movements(forward, n, ends)
    tags, _ = classify(forward, n, CUTS["strict"])
    result = dict(onward=legs, last_relay=movements(lots[lots["length"] >= 3], n, ends, last=True))
    for role in JOBS[2:]:
        result[role] = tuple(a[tags[role]] for a in legs)
    return result


def summarize(legs, n, minimum, pair, start):
    """Group by day first: neither many receipts nor many sales create extra days."""
    who, peer, day, qty = legs
    if (min(n, minimum) <= 0 or not np.isfinite(minimum) or np.any(day < start)
            or np.any(day >= start+LENGTH) or np.any(qty <= 0) or not np.isfinite(qty).all()):
        raise ValueError("Invalid date, quantity or unit")
    keys = who.astype(np.int64)*n + peer if pair else who.astype(np.int64)
    if not len(keys):
        return (np.empty(0, np.int64), np.empty(0, float), np.empty(0, int), np.empty(0, int))
    code = keys*LENGTH + (day-start)
    daily, ix = np.unique(code, return_inverse=True)
    daily_amount = np.bincount(ix, weights=qty)
    identifier, first, days = np.unique(daily // LENGTH, return_index=True, return_counts=True)
    mass = np.add.reduceat(daily_amount, first)
    material = np.add.reduceat((daily_amount >= minimum).astype(np.int64), first)
    return identifier, mass, days, material


def compare(early, later, minimum):
    """All late flow stays in the denominator, even for one-off deliveries."""
    source, before, days, large = early
    target, q, later_days, later_large = later
    where = np.searchsorted(source, target)
    linked = np.r_[source, -1][where] == target

    def previous(values):
        return np.where(linked, np.r_[values, 0][where], 0)

    common = previous(before)
    if len(q) and (not np.isfinite(q).all() or np.min(q) <= 0):
        raise ValueError("Invalid delivery amount")
    result = dict(earlier=float(before.sum()), total=float(q.sum()), senders=len(source),
                  active=len(target), recurring=int(linked.sum()), any=float(q[linked].sum()))
    for label, floor in (("tenth", .1), ("one", 1.), ("ten", 10.)):
        result["qty_"+label] = float(q[common >= minimum * floor].sum())
    for test, past, current in (("days", days, later_days), ("material", large, later_large)):
        for count in (1, 3, 5):
            prior = previous(past) >= count
            both = prior & (current >= count)
            label = f"{test}_{count}"
            result["prior_"+label] = float(q[prior].sum())
            result["both_"+label] = float(q[both].sum())
            result["count_"+label] = int(both.sum())
    if not result["any"] == result["prior_days_1"] == result["both_days_1"]:
        raise ValueError("Nonempty prior sales did not reproduce recurrence")
    return result


def observe(rows, good, n, ends, controls):
    old, new = goods_by_period(rows)
    amounts = float(old["qty"].sum()), float(new["qty"].sum())
    repeat, stages = controls["repeat"], controls["who"]
    np.testing.assert_allclose(amounts, [repeat["early"], repeat["late"]], atol=1e-6, rtol=2e-9)
    first, second = (jobs(v, n, ends) for v in (old, new))
    need = float((good+1)**2)
    output = {}
    for job in JOBS:
        ref = repeat["strict"].get(job)
        metrics = {}
        for label in ("person", "link"):
            person = label == "person"
            before = summarize(first[job], n, need, not person, FIRST)
            after = summarize(second[job], n, need, not person, MID+1)
            rec = compare(before, after, need)
            if ref is not None:
                key = "matched_first" if person else "matched_link"
                np.testing.assert_allclose([rec["earlier"], rec["total"], rec["any"]],
                                           [ref["early"], ref["late"], ref[key]], atol=1e-6, rtol=2e-9)
            else:
                np.testing.assert_allclose(rec["total"], stages[job]["total"], atol=1e-6, rtol=2e-9)
            if person:
                if ref is None:
                    rec["all_vintages"] = stages[job]["again"]
                    if rec["any"] > rec["all_vintages"]*(1 + 1.e-9) + 1.e-6:
                        raise ValueError("A newly made good must also occur in the full sample")
            else:
                for k, v in rec.items():
                    if k.startswith(("prior_", "both_")) or k == "any":
                        if v > metrics["person"][k]*(1 + 1.e-9) + 1.e-6:
                            raise ValueError("A repeated pair requires a repeated participant")
                if good == EXAMPLE[0] and job == "collector_wholesale" and n > max(EXAMPLE[1:]):
                    for tick, dataset in (("first", first[job]), ("second", second[job])):
                        who, peer, time, q = dataset
                        keep = (who == EXAMPLE[1]) & (peer == EXAMPLE[2])
                        rec[tick] = {str(day): float(q[keep & (time == day)].sum())
                                     for day in np.unique(time[keep])}
            metrics[label] = rec
        np.testing.assert_allclose([metrics["person"][k] for k in ("earlier", "total")],
                                   [metrics["link"][k] for k in ("earlier", "total")], rtol=1.e-10)
        output[job] = metrics
    return dict(good=good, unit=need, early=amounts[0], late=amounts[1], jobs=output)


class Discard:
    """Request detailed records from the existing observer without storing a second full stream."""
    def write(self, data):
        return len(data)


def replay(folder, tmp, staging, raw):
    e = load_checkpoint(folder/"state_450")
    n, m = e.state.stock.shape
    if (e.cycle != FIRST-1 or not np.array_equal(e.state.base_need,
                                                 np.broadcast_to(np.arange(1, m+1)**2, (n, m)))):
        raise ValueError("Wrong baseline units or opening date")
    saved = history(folder, FIRST, END)
    actual = read_records(folder, FIRST, END)
    e._inventory_choice_stride = 1_000_000
    e._trace_price_attempts = True
    signature = hashlib.sha256()
    stream = Chronological(tmp/"price_precise.exe", staging, e.state.stock,
                           FIRST, FIRST, END, archive=Discard())
    accepted, attempted, choices = [], 0, []
    try:
        for tick in range(FIRST, END+1):
            pre = {k: getattr(e.state, k).copy() for k in set(KEYS + INITIAL)}
            elasticity = e.state.market.elastic_need.copy()
            payload = _metrics_payload(e.step(), e)
            t = as_trades(e)
            decisions = decision_hashes(e, t)
            del e._price_attempts
            metrics, keys = saved[tick]
            if (e.cycle != tick or payload != metrics or decisions != keys
                    or len(t) != metrics["accepted_trade_count"] or not check_live(e)
                    or e._native_basket_execution["rayon_workers"] != 8):
                raise ValueError(f"{folder} decision mismatch at {tick}")
            signature.update(json.dumps([metrics, decisions], sort_keys=True, allow_nan=False).encode())
            check_actual(e, pre["stock"], t, actual, tick-FIRST)
            choices.append(evaluate(e.config, pre, e.state, t, elasticity))
            stream.record(e, pre, t, keep_original=False)
            accepted.append(len(t))
            attempted += metrics["proposed_trade_count"]
            if tick % 25 == 0:
                print(folder.name, m, tick, "decisions matched", flush=True)
        books, totals = stream.close()
    except BaseException:
        stream.abort()
        raise
    check_state(e, folder/"state_500")
    audit = dict(cycles=len(accepted), start=FIRST-1, trades=sum(accepted), decisions=signature.hexdigest())
    if raw["supplier_meta"] != audit:
        raise ValueError("The agent-level price and transfer audits disagree")
    ends = np.cumsum(accepted, dtype=np.int64)*2
    result = dict(observed=audit, attempts=attempted, ends=ends.tolist(), products={},
                  decisions=analyze(choices),
                  households=follow(actual, {k:np.stack([day[k] for day in choices]) for k in choices[0]}))
    for key, file, index in zip(POLICIES, stream.paths, books, strict=True):
        records = []
        for g, rows in slices(file, m):
            if g != len(records):
                raise ValueError("Out-of-order product")
            np.testing.assert_allclose(rows["qty"].sum(), totals["received"][:, g].sum(),
                                       rtol=2e-9, atol=1e-6)
            details = observe(rows, g, n, ends, raw["channels"][key][g])
            records.append(details)
        if len(records) != m or index["lifo"] != (key == "lifo"):
            raise ValueError("Incomplete sale audit")
        result["products"][key] = records
    return result


def verify(folder, root, tmp):
    stamp = settings(folder, tmp)
    m = stamp["dimensions"][1]
    sub = "price_assortment_forward" if m == 30 else "price_assortment_routes"
    path = root/sub/f"{m}_{folder.name}.json"
    raw = json.loads(path.read_bytes())
    gate = root/"price_assortment_routes"/"30_2129_buffer-hold.json"
    stamp["gate"] = digest(gate)
    if m == 30:
        stamp["replay"] = "forward-v1"
    if (stamp != raw["inputs"] or raw["routes"]["matched_cycles"] != END-START
            or raw["routes"]["end_state"] != "matched"):
        raise ValueError("Different or incomplete control ledger")
    methods = {k: digest(Path(__file__).with_name(k)) for k in METHODS}
    return raw, dict(reference=path.as_posix(), original=digest(path),
                     observer=methods, manifest=stamp)


def run(folder, root, tmp, out):
    raw, evidence = verify(folder, root, tmp)
    m = evidence["manifest"]["dimensions"][1]
    target = out/f"{m}_{folder.name}.json"
    if target.exists():
        rec = json.loads(target.read_bytes())
        if rec["inputs"] != evidence or rec["observed"] != raw["supplier_meta"]:
            raise ValueError("Incompatible sale evidence")
    else:
        with tempfile.TemporaryDirectory(dir=tmp) as staging:
            rec = replay(folder, tmp, Path(staging), raw)
        _atomic_write_json(target, dict(inputs=evidence, **rec))
    print(target.name, "checked", rec["attempts"], rec["observed"]["trades"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folders", type=Path, nargs="+", required=True)
    p.add_argument("--results", type=Path, default=Path("experiment_results"))
    p.add_argument("--out", type=Path, default=Path("experiment_results/price_sale_days"))
    p.add_argument("--tmp", type=Path, default=Path("tmp"))
    opt = p.parse_args()
    if len(set(opt.folders)) != len(opt.folders):
        p.error("Duplicate trajectory")
    opt.out.mkdir(exist_ok=True, parents=True)
    _worker_setup(8)
    with AwakeGuard():
        for source in opt.folders:
            run(source, opt.results, opt.tmp, opt.out)
