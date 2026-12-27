"""Audit one local deviation per consumption basket; never publish shadow trades."""
import argparse
import json
from pathlib import Path

import numpy as np

from emergent_money.agent_wave_probe import _worker_setup, native_binary_path
from emergent_money.long_run import load_checkpoint, _metrics_payload
from emergent_money.power_guard import AwakeGuard
from scripts.acceptance_history import digest
from scripts.analyze_positions import AGENTS, GOODS
from scripts.equal_capture import TRACE, OUT, PAIRS, SEEDS
from scripts.equal_cost import available
from scripts.mature_capture import BEGIN, FIRST, LAST, research_config, as_trades, check_state

DEST = Path("runs/order_2039_2053")
MODES = ("reference", "priority", "tight", "switch")


def screen(rows):
    # Opening terms only. In consumption the payer can only lose stock.
    feasible = available(*rows[:, [4, 5, 6, 8, 9]].T) > 0
    a, _, x, y = rows[feasible, :4].astype(int).T
    goods = np.zeros((AGENTS, GOODS, GOODS), bool)
    goods[a, x, y] = True
    needs = goods.any(axis=2).sum(axis=1)
    return np.flatnonzero(needs >= 2), int((needs > 0).sum())


def unpack(raw, actors, t):
    real = t[~t["inventory"]]
    real_rows = np.column_stack([real[k] for k in ("peer","x","y","x_net","y_gross","x_gross","y_net")])
    start = np.searchsorted(real["actor"], actors)
    end = np.searchsorted(real["actor"], actors, side="right")
    rows = len(actors)
    header = np.empty((rows, 4, 10))
    wallet = np.empty((rows, 4, GOODS, 6))
    got = np.zeros((rows, 4, GOODS))
    pay = np.zeros_like(got)
    pivot = np.zeros((rows, 3, 7))
    second = np.zeros_like(pivot)
    loc = 0
    for j, a in enumerate(actors):
        for mode in range(4):
            h = raw[loc:loc+10]
            if h[0] != a or h[1] != mode:
                raise ValueError("Invalid shadow header")
            header[j,mode] = h
            loc += 10
            size = int(h[7])*7
            trades = raw[loc:loc+size].reshape(-1, 7)
            expected = real_rows[start[j]:end[j]]
            if h[2] < 0:
                if not np.array_equal(expected, trades):
                    raise AssertionError((int(a), mode, expected[:5], trades[:5]))
            else:
                at = int(h[2])
                if not np.array_equal(expected[:at], trades[:at]) or tuple(expected[at,1:3]) != tuple(h[3:5]):
                    raise AssertionError("Wrong pivot")
                if mode == 2:
                    pivot[j, 0] = expected[at]
                    pivot[j, 1] = trades[at]
                    if len(expected) > at+1:
                        second[j, 0] = expected[at+1]
                    if len(trades) > at+1:
                        second[j, 1] = trades[at+1]
                elif mode == 3:
                    pivot[j, 2] = trades[at]
                    if len(trades) > at+1:
                        second[j, 2] = trades[at+1]
            loc += size
            wallet[j,mode] = raw[loc:loc+6*GOODS].reshape(GOODS,6)
            loc += 6*GOODS
            np.add.at(got[j,mode], trades[:,1].astype(int), trades[:,3])
            np.add.at(pay[j,mode], trades[:,2].astype(int), trades[:,4])
    if loc != len(raw) or not np.isfinite(raw).all():
        raise ValueError("Invalid data")
    np.testing.assert_allclose(pay, wallet[:,:,:,2], rtol=1.e-7, atol=1.e-7)
    for k in (0,3,4,5):
        np.testing.assert_array_equal(wallet[:,:,:,k], np.broadcast_to(wallet[:,0:1,:,k],got.shape))
    np.testing.assert_array_equal(header[:,2,2:7],header[:,3,2:7])
    return dict(header=header, wallet=wallet, got=got, pay=pay, pivot=pivot, second=second)


def capture(seed, stop):
    name = f"{seed}_inventory_bid"
    dest = DEST/name
    dest.mkdir(exist_ok=True, parents=True)
    metrics = PAIRS/name/"metrics.jsonl"
    log = metrics.read_bytes().splitlines()
    engine = load_checkpoint(TRACE/name/"state_374")
    if engine.cycle != BEGIN-1 or engine.config != research_config(seed):
        raise ValueError("Wrong starting state")
    engine._inventory_choice_stride = 1_000_000
    stats = dict(binary=digest(Path(native_binary_path())), source=digest(metrics), days={})
    for n in range(BEGIN, stop+1):
        if n >= FIRST:
            with np.load(OUT/name/f"pre_{n}.npz") as f:
                actors, active = screen(f["rows"])
            engine._order_actors = set(actors.tolist())
        step = engine.step()
        if _metrics_payload(step, engine) != json.loads(log[n-1]):
            raise AssertionError((name, n, "metrics mismatch"))
        t = as_trades(engine)
        with np.load(TRACE/name/f"trade_{n}.npz") as f:
            np.testing.assert_array_equal(t, f["trades"])
            np.testing.assert_array_equal(engine.state.stock, f["stock"])
            np.testing.assert_array_equal(engine.state.market.periodic_tce_cost, f["tce"])
        if n in (385,410):
            check_state(engine, Path("runs/payment_access_2039_2053")/name/f"state_{n}")
        if n < FIRST:
            continue
        data = unpack(engine._order_rows, actors, t)
        path = dest/f"baskets_{n}.npz"
        np.savez_compressed(path, raw=engine._order_rows)
        stats["days"][n] = dict(trades=len(t), payments=int((~t["inventory"]).sum()),
                                buyers=len(np.unique(t["actor"][~t["inventory"]])),
                                active=active, checked=len(actors), sha256=digest(path),
                                triggered=(data["header"][:,:,2] >= 0).sum(axis=0).tolist())
        if n % 10 == 0 or n == stop:
            print(name, n, stats["days"][n], flush=True)
    if stop == LAST:
        (dest/"verified.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stop", type=int, default=LAST, choices=range(FIRST, LAST+1))
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    _worker_setup(8)
    with AwakeGuard():
        for seed in args.seeds:
            capture(seed, args.stop)
