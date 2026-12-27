"""Revalue traced consumption outside the simulation, never in the agent rules."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from emergent_money.long_run import _atomic_write_json
from scripts.acceptance_history import digest
from scripts.price_distribution_report import GROUPS

KEY = ("population", "policy", "seed", "sample", "end")
RULES = ("buffer-hold", "stocked-hold")
MEASURES = ("any_intermediary", "not_linked", "three_plus", "combined", "farm_hub",
            "collector_wholesale", "collector_trade_joint", "dual_source", "full",
            "farm_hub_mixed", "collector_wholesale_batch", "mixed_split",
            "relaxed_farm_hub", "relaxed_collector_wholesale", "channel_collector")


def read_prices(path, checkpoint, n):
    # Hash and open the same handle. An accidental replacement must not mix two starts.
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != checkpoint:
            raise ValueError(f"Wrong opening checkpoint: {path}")
        f.seek(0)
        with np.load(f, allow_pickle=False) as saved:
            price = saved["state__market__average_price"].astype(float)
            base = saved["state__base_need"]
            if (price.shape != (30,) or base.shape != (n, 30) or
                    not np.isfinite(price).all() or np.any(price <= 0.) or
                    not np.array_equal(base[0], np.arange(1, 31)**2) or not np.all(base == base[0])):
                raise ValueError(f"Incorrect price or initial need: {path}")
            return price.tolist(), base[0].astype(float).tolist()


def extract(windows):
    result = {}
    for w in windows.values():
        f = Path(w["channel"])
        if digest(f) != w["extra"]:
            raise ValueError(f"Changed channel data: {f}")
        item = json.loads(f.read_bytes())
        if item["reference"] != w["original"] or item["dimensions"][1:] != [30, 100]:
            raise ValueError("Mismatched reference or panel size")
        root = Path(item["source"])
        person, arm = root.name.split("_", maxsplit=1)
        n = item["dimensions"][0]
        key = (n, arm, int(person), item["begin"], item["end"])
        if key in result or item["start"] >= item["begin"]:
            raise ValueError("Duplicate or misdated prices")
        path = root / f"state_{item['start']}" / "checkpoint_latest.npz"
        price, base = read_prices(path, item["checkpoint"], n)
        result[key] = dict(zip(KEY, key), start=item["start"], prices=price, base=base,
                           file=path.as_posix(), sha=item["checkpoint"])
    return result


def weight_sets(units, price, matched, base):
    units, price, base = (np.asarray(x, dtype=float) for x in (units, price, base))
    if (units.ndim != 1 or units.size == 0 or price.shape != units.shape or base.shape != units.shape
            or not np.isfinite([units, price, base]).all() or np.min([units, price, base]) <= 0):
        raise ValueError("All products need positive traced consumption, cost and base need")
    weights = dict(units=units, equal=np.ones_like(units), cost=price*units)
    if matched is not None:
        matched = np.asarray(matched, dtype=float)
        if matched.shape != units.shape or not np.isfinite(matched).all() or np.min(matched) <= 0:
            raise ValueError("Invalid common costs")
        weights.update(common_cost=matched*units, common_basket=matched*base)
    if any(not np.isfinite(v.sum()) or v.sum() <= 0 for v in weights.values()):
        raise ValueError("Invalid aggregate weight")
    return weights


def revalue(panel, prices, shared):
    rows = [panel[f"g{i}"] for i in range(30)]
    weights = weight_sets([r["traced"] for r in rows], prices["prices"], shared, prices["base"])
    shares = np.asarray([[r[k] for k in MEASURES] for r in rows], dtype=float)
    if not np.isfinite(shares).all() or np.any((shares < -1.e-10) | (shares > 1+1.e-10)):
        raise ValueError("Invalid product fractions")
    out = {}
    for group, (start, end) in GROUPS.items():
        w = slice(start, end)
        data = {}
        for label, mass in weights.items():
            local = mass[w]
            # One book, one window. Never pool kilos across seeds or conventions.
            avg = (local/local.sum()) @ shares[w, :]
            if label == "units" and not np.allclose(avg, [panel[group][k] for k in MEASURES],
                                                   atol=1.e-10, rtol=1.e-9):
                raise ValueError("Reweighting does not reconstruct the original report")
            data[label] = dict(zip(MEASURES, avg.tolist()), share=float(local.sum()/mass.sum()))
        out[group] = data
    for label in weights:
        if abs(sum(out[r][label]["share"] for r in ("rare", "middle", "common")) - 1.) > 1.e-10:
            raise ValueError("Inconsistent product bands")
    return out


def evaluate(rows, prices):
    panels = {}
    for r in rows:
        key = tuple(r[k] for k in KEY)
        cell = panels.setdefault((key, r["order"]), {})
        if r["group"] in cell:
            raise ValueError("Duplicate product")
        cell[r["group"]] = r
    if not prices or set(panels) != {(k, book) for k in prices for book in ("fifo", "lifo")}:
        raise ValueError("Mismatched price and volume panels")
    data = []
    for (key, book), panel in sorted(panels.items()):
        if panel.keys() != GROUPS.keys():
            raise ValueError("Incomplete panel")
        n, arm, s, first, end = key
        pair = [(n, a, s, first, end) for a in RULES]
        shared = None
        if arm in RULES and all(k in prices for k in pair):
            a, b = [prices[k] for k in pair]
            if a["start"] != b["start"] or a["base"] != b["base"]:
                raise ValueError("Incompatible opening periods or baskets")
            shared = np.sqrt(np.asarray(a["prices"])*b["prices"])
        results = revalue(panel, prices[key], shared)
        for group, values in results.items():
            data.append(dict(zip(KEY, key), order=book, group=group, values=values))
    return data


def write(source, out):
    raw = json.loads(source.read_bytes())
    prices = extract(raw["windows"])
    detail = evaluate(raw["detail"], prices)
    _atomic_write_json(out, dict(script=digest(Path(__file__)), source=digest(source),
                                 windows=list(prices.values()), detail=detail))
    print(len(prices), "verified opening baskets", len(detail), "weighted rows")


def verify(source, weights):
    """Recalculate all indices from the archived costs, without opening local run states."""
    records = json.loads(weights.read_bytes())
    raw = json.loads(source.read_bytes())
    prices = {tuple(x[k] for k in KEY):x for x in records["windows"]}
    if (records["source"]!=digest(source) or len(prices)!=len(records["windows"])
            or len(prices)!=len(raw["windows"])):
        raise ValueError("Wrong or incomplete archive")
    for item in prices.values():
        n = item["population"]
        if (item["start"]>=item["sample"] or n<=0 or len(item["prices"])!=30 or
                item["base"]!=(np.arange(1,31)**2).tolist() or len(item["sha"])!=64):
            raise ValueError("Invalid archived opening metadata")
    rebuilt = evaluate(raw["detail"], prices)
    if len(rebuilt)!=len(records["detail"]):
        raise ValueError("Missing or repeated weighted records")
    for actual, saved in zip(rebuilt,records["detail"],strict=True):
        if (any(actual[k]!=saved[k] for k in (*KEY, "order", "group")) or
                actual["values"].keys()!=saved["values"].keys()):
            raise ValueError("Wrong weighted record")
        for method, row in actual["values"].items():
            numbers = saved["values"][method]
            if (row.keys()!=numbers.keys() or
                    not np.allclose([row[k] for k in row],[numbers[k] for k in row],
                                    atol=1.e-12,rtol=1.e-12,equal_nan=False)):
                raise ValueError("Inconsistent archived weights")
    print(len(prices),"archived windows reweighted; checkpoints not opened")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.verify:
        verify(args.source, args.verify)
    else:
        write(args.source, args.out)
