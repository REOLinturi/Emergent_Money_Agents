"""Preserve upstream delivery days and bilateral histories, without changing any trades."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import _atomic_write_json
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.benchmark_price_search import priority
from scripts.measure_price_cycles import verify_checkpoint
from scripts.observe_price_chains import history
from scripts.price_assortment_routes import slices
from scripts.price_lot_sources import Chronological, KEYS
from scripts.price_relationships import (N, M, Contact, advance, align, common, pack,
                                         qualified, checked_schedule)
from scripts.price_sale_days import Discard, POLICIES, FIRST, MID, END, LENGTH, goods_by_period
from scripts.price_shelf_future import launch, SEEDS
from scripts.price_sourcing import material_days, schedules
from scripts.price_sourcing_scale import SIZES, verified

CHANNELS = ("own", "direct", "onward", "received", "delivered")


def channels(group, good, start, ends, n=N):
    """The first buyer consumes, sends to a final consumer or supplies another intermediary."""
    if (len(ends) != 2*LENGTH or np.any(np.diff(ends) < 0) or np.any(group["length"] < 2)
            or np.any(group["good"] != good) or np.any(group["first"] < 1)):
        raise ValueError("Malformed origin rows")
    days = FIRST + np.searchsorted(ends, group["first"], side="left")
    maker, first = group["route"][:, :2].astype(np.int64).T
    if (np.any(maker == first) or np.any(first >= n) or np.any(maker >= n)
            or np.any(days < group["birth"]) or np.any(days > group["tick"])):
        raise ValueError("Inconsistent source identity or transfer date")
    edges = first*n + maker
    out = {}
    for key, depth in (("own", 2), ("direct", 3)):
        take = group["length"] == depth
        out[key] = material_days(edges[take], days[take], group["qty"][take], start, good)
    deep = schedules(group[group["length"] >= 4], good, start, n, ends)
    out.update(onward=deep["supplier"], received=deep["in"], delivered=deep["out"])
    amount = sum(out[k][2].sum() for k in CHANNELS[:3])
    if not np.isclose(amount, group["qty"].sum(), rtol=2.e-9, atol=1.e-6):
        raise ValueError("Some external consumption was missed")
    return out


def reduce_days(rows, targets=None):
    """Save sparse nonempty dates. The short channels are only needed on original links."""
    out = {}
    for part, rec in enumerate(rows):
        for kind in CHANNELS:
            keys, mask, _ = rec[kind]
            take = mask != 0
            if kind in ("own", "direct"):
                if targets is None:
                    continue
                take &= np.isin(keys, targets, assume_unique=True)
            out[f"{part}_{kind}_ids"] = keys[take]
            out[f"{part}_{kind}_mask"] = mask[take]
    return out


def read_days(path, second):
    with np.load(path, allow_pickle=False) as data:
        def entry(prefix):
            keys, masks = data[prefix+"_ids"], data[prefix+"_mask"]
            if (keys.ndim != 1 or masks.ndim != 1 or np.any(masks == 0) or np.any(keys < 0)
                    or np.any(keys >= N*N) or keys.dtype.kind not in "ui" or masks.dtype != np.uint32):
                raise ValueError("Invalid day series")
            return checked_schedule(keys, masks, np.ones(len(keys)))
        return [{k: entry(f"{part}_{k}") for k in (CHANNELS if second else CHANNELS[2:])}
                for part in range(2)]


def pair_keys(g, pairs, n=N):
    """Ledger IDs are intermediary first. Trade witnesses use supplier first."""
    return pack(g, pairs % n, pairs // n, n)


def files(work, good, after):
    return [work/f"g{good}_{book}_{END if after else FIRST-1}.npz" for book in POLICIES]


def risk_sets(work, size):
    groups = []
    for g in range(size):
        links = []
        for f in files(work, g, False):
            a, b = read_days(f, False)
            links.append(common(qualified(a["onward"], 1), qualified(b["onward"], 1)))
        groups.append(np.union1d(*links))
    return groups


def assignments(work, g, book):
    if book in POLICIES:
        paths = (files(work, g, second)[POLICIES.index(book)] for second in (False, True))
        return [r for f, late in zip(paths, (False, True), strict=True) for r in read_days(f, late)]
    if book != "joint":
        raise ValueError("Unknown inventory convention")
    return [{k: align(x[k], y[k]) for k in x}
            for x, y in zip(*(assignments(work, g, b) for b in POLICIES), strict=True)]


def observe(folder, work, tmp, opening, seed, size, control, result, witness):
    later = opening == END
    expected = result["checks"][str(opening)]
    e = launch(folder/f"state_{opening}", opening, seed, size)
    if later:
        dest = Path(control["folder"])
        journal = verified(dest/"observations.json", control["journal"])
        expected_days = {r["cycle"]: (r["metrics"], r["decisions"]) for r in journal["rows"]}
        witness.snapshot(opening, e.state.friend_id)
    else:
        expected_days = history(folder, FIRST, END)
        dest = folder
    if (len(expected_days) != 50 or e.state.stock.dtype != np.float64
            or not np.array_equal(e.state.base_need, np.broadcast_to(np.arange(1, size+1)**2, (N, size)))):
        raise ValueError("Incompatible history or quantity units")
    seq = hashlib.sha256()
    proposals, totals = 0, []
    with tempfile.TemporaryDirectory(dir=tmp) as staging:
        stream = Chronological(tmp/"price_precise.exe", Path(staging), e.state.stock,
                               FIRST, FIRST, END, archive=Discard())
        try:
            for i in range(1, 51):
                t = opening+i
                pre = {k: getattr(e.state, k).copy() for k in KEYS}
                trades, metrics, decisions = advance(e, t)
                if (metrics, decisions) != expected_days[t]:
                    raise ValueError(f"Different decisions at {t}")
                if later:
                    witness.add(t, trades)
                    witness.snapshot(t, e.state.friend_id)
                seq.update(json.dumps([metrics, decisions], sort_keys=True, allow_nan=False).encode())
                proposals += metrics["proposed_trade_count"]
                totals.append(len(trades))
                stream.record(SimpleNamespace(cycle=FIRST-1+i, config=e.config, state=e.state),
                              pre, trades, keep_original=False)
                if i == 50 or (later and i == 25):
                    verify_checkpoint(e, dest/f"state_{t}")
                if i % 25 == 0:
                    print(size, seed, t, "whole trajectory check", flush=True)
            checks, flows = stream.close()
        except BaseException:
            stream.abort()
            raise
        comparison = dict(start=opening, cycles=len(totals), trades=sum(totals), decisions=seq.hexdigest())
        if comparison != expected["metrics"] or proposals != expected["attempts"]:
            raise ValueError("Not the reference replay")
        ends = 2*np.cumsum(totals, dtype=np.int64)
        targets = risk_sets(work, size) if later else [None]*size
        for book, src, check in zip(POLICIES, stream.paths, checks, strict=True):
            if check["lifo"] != (book == "lifo"):
                raise ValueError("Swapped books")
            mass = []
            for g, rows in slices(src, size):
                np.testing.assert_allclose(rows["qty"].sum(), flows["received"][:, g].sum(),
                                           rtol=2.e-9, atol=1.e-6)
                periods = goods_by_period(rows)
                mass.append([float(group["qty"].sum()) for group in periods])
                daily = [channels(group, g, t, ends) for group, t in zip(periods, (FIRST, MID+1), strict=True)]
                np.savez(work/f"g{g}_{book}_{opening}.npz", **reduce_days(daily, targets[g]))
            if len(mass) != size or np.asarray(mass).sum(axis=0).tolist() != expected["fresh_external"][book]:
                raise ValueError("Different consumption totals")
    return dict(observed=comparison, proposals=proposals)


def sources(root, tmp):
    raw = root/"price_sourcing.json"
    rec = json.loads(raw.read_bytes())
    proof = rec["inputs"]
    future = verified(root/"price_shelf_future.json", proof["files"]["price_shelf_future.json"])
    scripts = {**proof["sources"], "price_sourcing_scale.py": digest(Path(__file__).with_name("price_sourcing_scale.py")),
               Path(__file__).name: digest(Path(__file__))}
    if (any(digest(Path(__file__).with_name(k)) != v for k, v in scripts.items())
            or digest(tmp/"price_precise.exe") != proof["exe"]):
        raise ValueError("Input ledger or replay methods changed")
    return dict(sourcing=digest(raw), binary=digest(native_binary_path()), sources=scripts), rec, future


def run(root, runs, tmp, size, seed):
    if priority() != 64:
        raise ValueError("Require Idle priority")
    signature, rec, continuation = sources(root, tmp)
    tag = f"{size}_{seed}"
    work = runs/"price_supplier_days"/tag
    work.mkdir(parents=True, exist_ok=True)
    file = work/"complete.json"
    if file.exists():
        manifest = json.loads(file.read_bytes())
        if signature != manifest["inputs"] or any(digest(work/k) != v for k, v in manifest["files"].items()):
            raise ValueError("Stale or changed schedule")
        print(tag, "validated existing data", flush=True)
        return
    if any(work.iterdir()):
        raise ValueError("Use a fresh destination, incomplete observation present")
    ref = rec["cases"][tag]
    item = continuation["cases"][str(size)]
    folder = runs/("price_ten" if size == M else "price_assortment")/f"{seed}_stocked-hold"
    gate = verified(Path(item["proof"][str(seed)]["source"]), item["proof"][str(seed)]["original"])
    old = gate["inputs"]["manifest"]
    control = item["followup"][str(seed)]
    if (digest(folder/"complete.json") != old["history"] or old["native"] != signature["binary"]
            or old["source"] != folder.as_posix() or (ref["goods"], ref["seed"]) != (size, seed)
            or any(digest(Path(control["folder"])/f"state_{k}"/f"checkpoint_latest.{ext}") != val
                   for k, data in control["states"].items() for ext, val in data["hashes"].items())):
        raise ValueError("Mismatched economic records")
    with tempfile.TemporaryDirectory(dir=tmp) as scratch:
        path = Path(scratch)
        proof = [observe(folder, path, tmp, FIRST-1, seed, size, control, ref, None)]
        pairs = risk_sets(path, size)
        selected = np.sort(np.concatenate([pair_keys(g, p) for g, p in enumerate(pairs)]))
        witness = Contact(selected)
        proof.append(observe(folder, path, tmp, END, seed, size, control, ref, witness))
        pairs = witness.finish()
        np.savez(path/"contacts.npz", ids=selected, out=pairs["out"], back=pairs["back"],
                 met=pairs["met"], available=witness.availability(selected))
        for g in range(size):
            group = assignments(path, g, "joint")
            origin = common(*(qualified(p["onward"], 3) for p in group[:2]))
            if len(origin) != ref["products"][g]["onward"]["joint"]["3"]["sources"]:
                raise ValueError("Day-by-day check did not reproduce initial links")
        # Publish only complete, reconciled, compact dates, never the temporary lot streams.
        for f in path.glob("*.npz"):
            f.rename(work/f.name)
    files_saved = {f.name: digest(f) for f in work.glob("*.npz")}
    if len(files_saved) != 4*size+1:
        raise ValueError("Incomplete publication")
    _atomic_write_json(file, dict(goods=size, seed=seed, inputs=signature, files=files_saved, runs=proof))
    print(tag, "tracked", len(selected), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("experiment_results"))
    p.add_argument("--tmp", type=Path, default=Path("tmp"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--goods", type=int, required=True, choices=SIZES)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        run(args.results, args.runs, args.tmp, args.goods, args.seed)
