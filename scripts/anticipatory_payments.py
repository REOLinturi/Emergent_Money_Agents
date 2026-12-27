"""Replay a sampled purchase cohort. Never feed an alternative back to the simulation."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from scripts.analyze_inventory_choices import spends_later
from scripts.audit_trade_memory import fork
from scripts.mature_capture import as_trades, check_state
from scripts.payment_access import step
from scripts.run_inventory_pairs import standardization_configs
from scripts.run_stock_comparison import stock_configs
from scripts.trace_inventory_choices import audit, FIELDS


def cohort(rows, trades, past):
    r = dict(zip(FIELDS, rows.T, strict=True))
    idx, g = r["index"].astype(int), r["g"].astype(int)
    a = trades["actor"][idx]
    winners = np.flatnonzero(trades["x"][idx] == g)
    i = idx[winners]
    key = a*30+g
    def payments(t):
        p = t[~t["inventory"]]
        return p["actor"]*30+p["y"]
    prior = np.bincount(payments(past), minlength=90000)[key]
    today = np.isin(key, payments(trades))
    if (r["q"] < r["no_pay_q"]).any():
        raise ValueError("Nonmonotone memory effect")
    alternative = (trades["x"][idx] != g) & (r["q"] > 0) & (r["no_pay_q"] > 0)
    survivor = np.bincount(idx, alternative)[i] > 0
    delta = (r["q"] - r["no_pay_q"])[winners]
    covered = (r["stock"] >= r["need"])[winners]
    before = covered & ~today[winners]
    extra = before & (delta > 0)
    if np.any(extra & (prior[winners] == 0)):
        raise ValueError("Effect without earlier payment")
    gate = extra & (r["no_pay_q"][winners] == 0)
    masks = dict(all=np.ones(len(i), bool), covered=covered, before=before,
                 previous=before & (prior[winners] > 0), extra=extra, gate=gate,
                 strict=gate & survivor, unaffected=before & (delta == 0))
    return i, delta, masks, r["rate"][winners] * r["pay_ask"][winners] * r["q"][winners]


def follow(engine, t, i, delta, before, run_rows):
    # Independent balances per purchase. Reuse a slot only across distinct (payer, good) keys.
    positions, picks, increments, origins = {}, {}, {}, {}
    for j in np.flatnonzero(before):
        tx = int(i[j])
        key = (int(t["actor"][tx]), int(t["x"][tx]))
        h = positions.get(key, 0)
        picks[tx] = h
        if 0 < delta[j] < t["x_net"][tx]:
            # The native audit tracks the whole purchase and the extra quantity separately.
            origins[h, *key] = -1
            h += 1
            increments[tx] = (h, float(delta[j]))
        positions[key] = h+1
        origins[h, *key] = j
    depth = max(6, max(positions.values(), default=0))
    engine._payment_access = np.zeros((depth, *engine.state.stock.shape))
    engine._inventory_choice_stride = 1_000_000
    flags = {k:np.zeros(len(i), bool) for k in ("essential", "depleted", "short")}
    future = []
    for day in range(4):
        engine._payment_picks = picks if not day else {}
        engine._payment_increments = increments if not day else {}
        metrics, r = step(engine, 5+day)
        if metrics != run_rows[engine.cycle-1]:
            raise ValueError(f"Different metrics at {engine.cycle}")
        actual = as_trades(engine)
        if not day:
            np.testing.assert_array_equal(actual, t)
            continue
        future.append(actual)
        tags = np.array(engine._payment_tags, dtype=int).reshape(-1, 2)
        ix = tags[:, 0]
        if len(ix) != len(r["q"]) or actual["inventory"][ix].any():
            raise ValueError("Incorrect payment link")
        for field, column in (("actor","actor"), ("peer","peer"), ("x","x"), ("y","y"),
                              ("q","x_net"), ("gross","y_gross")):
            np.testing.assert_array_equal(r[field], actual[column][ix])
        pos = np.array([origins[h, int(actual["actor"][k]), int(actual["y"][k])]
                        for k, h in tags], dtype=int)
        selected = pos >= 0
        pos = pos[selected]
        r = {k:v[selected] for k,v in r.items()}
        source = t[i[pos]]
        amount = np.where(delta[pos] > 0, delta[pos], source["x_net"])
        if np.any(r["removed"] > amount):
            raise ValueError("Overdrawn shadow lot")
        valid = (source["peer"] != r["peer"]) & (source["y"] != r["x"])
        essential = valid & (r["lot_best"] == 0)
        flags["essential"][pos[essential]] = True
        flags["depleted"][pos[valid & (r["retained"] < r["q"])]] = True
        flags["short"][pos[essential & (r["spare"] >= 0) & (r["time"] > r["spare"])]] = True
    flags["spend"] = spends_later(t[i], np.concatenate(future))
    if np.any(flags["essential"] & ~flags["spend"]):
        raise ValueError("Unlinked payment")
    return flags


def buyers(t, idx, masks, population):
    a = t["actor"][idx]
    goods = t["x"][idx]
    result = {}
    for label, selection in (("rare", goods < 8), ("other", goods >= 8), ("g0", goods == 0)):
        stats = {}
        for key in ("before", "previous", "extra", "gate", "strict"):
            per_actor = np.bincount(a[selection & masks[key]], minlength=population)
            stats[key] = dict(orders=int(per_actor.sum()), agents=int((per_actor > 0).sum()),
                              repeated=int((per_actor > 1).sum()), maximum=int(per_actor.max()))
        result[label] = stats
    return result


def sample(folder, cfg, start, reference=None):
    rows = [json.loads(x) for x in (folder/"metrics.jsonl").read_bytes().splitlines()]
    e = load_checkpoint(folder/f"state_{start}")
    if e.config != cfg or e.cycle != start:
        raise ValueError("Wrong baseline")
    past = []
    e._inventory_choice_stride = 1_000_000
    for _ in range(5):
        if _metrics_payload(e.step(), e) != rows[e.cycle-1]:
            raise ValueError(f"Warm-up mismatch at {e.cycle}")
        past.append(as_trades(e))
    if reference is None:
        snapshot = fork(e, cfg)
    e._inventory_choice_stride = 1
    if _metrics_payload(e.step(), e) != rows[e.cycle-1]:
        raise ValueError("Choice log mismatch")
    t = as_trades(e)
    options = e._inventory_choices.reshape(-1, len(FIELDS))
    audit(options, t, e.cycle, 1)
    idx, delta, masks, cost = cohort(options, t, np.concatenate(past))
    if reference is not None:
        for key, mask in masks.items():
            np.testing.assert_array_equal(np.bincount(t["x"][idx[mask]], minlength=30), reference[key]["n"])
        return buyers(t, idx, masks, cfg.population)
    del e, options, past
    print(folder.name, start+6, len(idx), int(masks["extra"].sum()), flush=True)
    flags = follow(snapshot, t, idx, delta, masks["before"], rows)
    # Complete the replay to the same ten-cycle boundary as the payment audit.
    snapshot._payment_picks = {}
    if step(snapshot, 9)[0] != rows[snapshot.cycle-1]:
        raise ValueError("End mismatch")
    if start == 490:
        check_state(snapshot, folder)
    goods = t["x"][idx]
    def counts(mask, weights=None):
        return np.bincount(goods[mask], weights=None if weights is None else weights[mask],
                           minlength=30).tolist()
    return {key:dict(n=counts(m), value=counts(m,cost),
                     extra_value=counts(m,cost*delta/t["x_net"][idx]),
                     **{k:counts(m & flag) for k,flag in flags.items() if k=="spend" or key not in ("all","covered")})
            for key,m in masks.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--starts", type=int, nargs="+", default=[490,40,300,150])
    p.add_argument("--buyers-for", type=Path, help="Count distinct buyers in previously audited cohorts")
    args = p.parse_args()
    _worker_setup(8)
    cfgs = standardization_configs()
    manifest = json.loads((args.root/"experiment.json").read_bytes())
    build = hashlib.sha256(native_binary_path().read_bytes()).hexdigest()
    if build != manifest["native_sha256"] or stock_configs(manifest["configs"]) != {k: asdict(c) for k,c in cfgs.items()}:
        raise ValueError("Mismatched research build or run")
    reference = json.loads(args.buyers_for.read_bytes()) if args.buyers_for else None
    report = dict(native_sha256=build, arms={name:{} for name in cfgs})
    if reference is not None:
        if reference["native_sha256"] != build or "order_sha256" in reference:
            raise ValueError("Wrong order study")
        report["order_sha256"] = hashlib.sha256(args.buyers_for.read_bytes()).hexdigest()
    if args.output.exists():
        expected = report.get("order_sha256")
        report = json.loads(args.output.read_bytes())
        if report["native_sha256"] != build or expected != report.get("order_sha256"):
            raise ValueError("Different capture build")
    with AwakeGuard():
        for start in args.starts:
            for name,cfg in cfgs.items():
                if str(start) in report["arms"][name]:
                    continue
                previous = reference["arms"][name][str(start)] if reference is not None else None
                report["arms"][name][str(start)] = sample(args.root/name, cfg, start, previous)
                tmp = args.output.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, allow_nan=False))
                tmp.replace(args.output)
                print(name, start+6, "saved", flush=True)
