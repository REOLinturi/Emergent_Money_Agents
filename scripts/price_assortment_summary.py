"""Matched 10,000-person histories: isolate catalogue settings, not the mechanical budget."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.continue_price_network import schedule, verified_states
from scripts.measure_price_cycles import scaled_config
from scripts.price_matched_scale import PERIODS, POLICIES, SEEDS, measure
from scripts.run_price_assortment import SOURCES, verify_row
from scripts.price_assortment_supplement import EXTRA, load

REPORTS = (*PERIODS, (451, 500))
CHECKS = (41, 151, 301, 451)


def categories(m):
    if m not in (30, 100):
        raise ValueError("Unplanned catalogue")
    size = (m+3)//4
    return dict(all=range(m), rare=range(size), other=range(size,m), eight=range(8),
                g0=range(1), last=range(m-1,m))


def ratio(a, b):
    return float(a / b) if b else None


def leadership(pay):
    """Treat ties explicitly; changes are measured on adjacent unique-leader days."""
    if pay.ndim != 2 or not pay.size or not np.isfinite(pay).all() or np.any(pay < 0):
        raise ValueError("Invalid payment history")
    totals = pay.sum(axis=1)
    leaders = pay == pay.max(axis=1, keepdims=True)
    solo = (leaders.sum(axis=1) == 1) & (totals > 0)
    top = pay.argmax(axis=1)
    valid = solo[:-1] & solo[1:]
    changed = (top[1:] != top[:-1]) & valid
    shares = pay[totals > 0]/totals[totals > 0, None]
    pooled = pay.sum(axis=0)
    peaks = np.flatnonzero(pooled == pooled.max()).tolist() if pooled.max() else []
    return dict(observed=int((totals > 0).sum()), sole=int(solo.sum()),
                tied=int(((~solo) & (totals > 0)).sum()),
                leaders=np.bincount(top[solo], minlength=pay.shape[1]).tolist(),
                distinct=len(np.unique(top[solo])), switched=int(changed.sum()),
                adjacent=int(valid.sum()), pooled=peaks, largest=ratio(pooled.max(), pooled.sum()),
                daily_top=float(shares.max(axis=1).mean()) if len(shares) else None,
                daily_hhi=float(np.square(shares).sum(axis=1).mean()) if len(shares) else None)


def by_group(sample, cols):
    """Count sellers and focus only where output is positive. Do not mix units of goods."""
    positive = sample["output"][:,cols] > 0
    pay = sample["pay"][:,cols].sum()

    def mean(k):
        a = sample[k][:,cols][positive]
        return float(a.mean()) if a.size else None

    def share(k):
        return ratio(sample[k][:,cols].sum(), sample[k].sum())

    def scaled(k, base):
        num, den = sample[k][:,cols].sum(axis=0), sample[base][:,cols].sum(axis=0)
        return float((num[den > 0]/den[den > 0]).mean()) if (den > 0).any() else None

    v = dict(produced=int(positive.sum()), possible=positive.size,
             active=mean("active"), effective=mean("effective"), share=mean("share"),
             focus=mean("focus"), speed=mean("speed"),
             focus90=ratio((positive & (sample["focus"][:,cols] >= .9)).sum(), positive.sum()),
             few=ratio((positive & (sample["effective"][:,cols] <= 5.)).sum(), positive.sum()),
             merchant_count=float(sample["merchants"][:,cols].mean()),
             flow_per_use=scaled("gross","consumption"), losses_per_use=scaled("losses","consumption"),
             stock_per_use=scaled("inventory","consumption"), spoilage_per_use=scaled("spoilage","consumption"),
             purchases=int(pay), payment_share=share("pay"))
    if "pay_value" in sample:
        v.update(value_share=share("pay_value"), diverse_share=share("pay_diverse"),
                 people_share=share("pay_people"),
                 diverse_if_used=ratio(sample["pay_diverse"][:,cols].sum(),sample["pay_people"][:,cols].sum()),
                 breadth=ratio(sample["pay_pairs"][:,cols].sum(),sample["pay_people"][:,cols].sum()))
    return v


def products(rows, m):
    if len(rows) != 500 or [r["cycle"] for r in rows] != list(range(1,501)):
        raise ValueError("Invalid cycle sequence")
    series = {k:np.asarray([r["products"][k] for r in rows]) for k in rows[0]["products"]}
    if not all(k in series for k in EXTRA):
        raise ValueError("Wrong per-product observer")
    for k,v in series.items():
        if v.shape != (500,m) or not np.isfinite(v).all() or np.any(v < 0):
            raise ValueError(f"Unusable {k}")
    group = categories(m)
    rare = np.arange(m) < len(group["rare"])
    for row in rows:
        a,p = row["products"],row["prices"]
        if sum(a["pay"]) != p["consume"] or sum(a["pay"][:rare.sum()]) != p["rare_consume"]:
            raise ValueError("Different classified payments")
        verify_row(p, a, rare)
    if (np.any(series["focus"] > 1.0001)
            or np.any(series["share"] > 1.00001)
            or np.any(series["active"] > 10000)
            or np.any(series["effective"] > series["active"] + 1.e-6)
            or np.any(series["effective"] * series["share"] + 1.e-5 < (series["output"] > 0))
            or np.any((series["output"] > 0) != (series["active"] > 0))):
        raise ValueError("Impossible production or concentration")

    out = {}
    for first, last in REPORTS:
        sample = {k:v[first-1:last] for k,v in series.items()}
        out[f"{first}-{last}"] = dict(
            groups={k:by_group(sample,cols) for k,cols in group.items()},
            payments={k:leadership(sample[k]) for k in ("pay","pay_value","pay_diverse") if k in sample},
            goods=[by_group(sample,[g]) for g in range(m)])
    return out


def validate(meta, m, seed, arm, native):
    cfg = scaled_config(seed, arm, 10000, m, 100)
    if (meta["config"] != asdict(cfg) or meta["native"] != native
            or (meta["start"],meta["end"],meta["arm"],meta["seed"]) != (0,500,arm,seed)
            or not np.all(np.diff(cfg.base_need_vector()) > 0)
            or any(digest(Path(__file__).with_name(k)) != v for k,v in meta["scripts"].items())):
        raise ValueError("History, active network, native, code or price rule changed")
    if m == 100 and (meta["workers"] != 8 or set(meta["scripts"]) != set(SOURCES)):
        raise ValueError("Unmatched measurement procedure")
    return cfg.cycle_time_budget


def audit_replay(report, native, expected):
    replay = json.loads(report.read_bytes())
    if (replay["current"] != native or set(replay["cases"]) != {p.as_posix() for p in expected}
            or set(replay["scripts"]) != set(SOURCES) | {"check_price_assortment.py"}
            or any(digest(Path(__file__).with_name(k)) != v for k,v in replay["scripts"].items())):
        raise ValueError(f"{report}: different binary, scripts or run list")
    return replay["cases"]


def phase_keys(later):
    """Match the JSON representation of just the three drawdown threshold keys."""
    phases = {}
    for period, view in later["phases"].items():
        counts = view["counts"]
        if set(counts) != {5, 10, 20}:
            raise ValueError(f"Different drawdown thresholds: {period}")
        phases[period] = dict(view, counts={str(k): v for k,v in counts.items()})
    return dict(later, phases=phases)


def table(folder, m, seed, arm, native, replay, history, supplement):
    path = folder / f"{seed}_{arm}"
    meta = json.loads((path/"trial.json").read_bytes())
    budget = validate(meta, m, seed, arm, native)
    status = verified_states(path, meta, deep=True)
    data = replay[path.as_posix()]
    if (status["cycles"] != 500 or data["goods"] != m or data["native"] != native
            or data["settings"] != digest(path/"trial.json") or data["reference"] != digest(path/"complete.json")
            or tuple(t["cycle"] for t in data["results"]) != CHECKS):
        raise ValueError("Wrong restart checks")
    rows = []
    for stop in schedule(0,500):
        rows.extend(json.loads((path/f"rows_{stop}.json").read_bytes()))
    if m == 30:
        rows = load(supplement,path,seed,arm,meta,status,rows)
    by_product = products(rows, m)
    for check in data["results"]:
        t = check["cycle"]
        row = rows[t-1]
        if (check["decisions"] != row["decisions"] or check["prices"] != row["prices"]
                or check["trades"] != row["metrics"]["accepted_trade_count"]
                or check["attempts"] != row["metrics"]["proposed_trade_count"]
                or check["start"] != status["archives"][f"state_{t-1}"]):
            raise ValueError("Decision trace differs")
    later = phase_keys(measure(folder, 10000, seed, arm))
    if m == 30 and later != history["pairs"][arm][str(seed)]["large"]:
        raise ValueError("Reference outcomes changed")
    for key, entry in later["summary"].items():
        group = by_product[key]["groups"]["rare"]
        if group["payment_share"] != entry["rare_pay"]:
            raise ValueError("Inconsistent payment shares")
        np.testing.assert_allclose([group["value_share"], group["diverse_share"], group["diverse_if_used"]],
                                   [entry["rare_paid"],entry["rare_diverse_share"],entry["diverse_if_rare"]],
                                   rtol=1.e-10, atol=1.e-12)
    residual = max(r["checks"]["max_error_fraction"] for r in rows)
    if not 0 <= residual <= 1 or any(r["prices"]["loss"] for r in rows):
        raise ValueError("Ledger or material individual loss")
    return dict(**later, products=by_product, budget=float(budget), goods=m,
                max_balance_fraction=residual, source=path.as_posix())


def compare(left, right):
    if (left["goods"], right["goods"]) != (30, 100):
        raise ValueError("Unplanned comparison")
    out = {}
    for period, values in left["summary"].items():
        other = right["summary"][period]
        # Never treat goods, trades or physical efficiency in incompatible units as welfare.
        exclude = {"average_efficiency", "real_units", "trade_units"}
        out[period] = {k: (other[k]-v if v is not None and other[k] is not None else None)
                       for k,v in values.items() if k not in exclude}
    return out


def run(settings):
    history = json.loads(settings.history.read_bytes())
    if history["script"] != digest(Path(__file__).with_name("price_matched_scale.py")):
        raise ValueError("Different macro method")
    native = history["binary"]
    tables = {}
    for folder,m,report in ((settings.narrow,30,settings.replay30),(settings.wide,100,settings.replay100)):
        expected = [folder / f"{s}_{r}" for s in SEEDS for r in POLICIES]
        replay = audit_replay(report,native,expected)
        for arm in POLICIES:
            for seed in SEEDS:
                target = tables.setdefault(arm, {}).setdefault(str(seed), {})
                target[str(m)] = table(folder,m,seed,arm,native,replay,history,settings.supplement)
                if m == 100:
                    target["difference"] = compare(target["30"],target["100"])
                print(folder.name,m,arm,seed,"verified",flush=True)
    scripts = {k:digest(Path(__file__).with_name(k)) for k in (
        Path(__file__).name, "price_matched_scale.py", "analyze_price_continuation.py",
        "price_breadth.py", "analyze_price_trials.py", "price_network_stats.py")}
    return dict(native=native, reference=digest(settings.history), methods=scripts,
                supplement=digest(settings.supplement/"verified.json"),
                restarts=[digest(settings.replay30),digest(settings.replay100)], pairs=tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--narrow",type=Path,default=Path("runs/price_ten"))
    p.add_argument("--wide",type=Path,default=Path("runs/price_assortment"))
    p.add_argument("--history",type=Path,default=Path("experiment_results/price_matched_scale.json"))
    p.add_argument("--replay30",type=Path,default=Path("experiment_results/price_check_assortment_base.json"))
    p.add_argument("--replay100",type=Path,default=Path("experiment_results/price_check_assortment_wide.json"))
    p.add_argument("--supplement",type=Path,default=Path("experiment_results/price_assortment_payments"))
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        _atomic_write_json(args.out,run(args))
